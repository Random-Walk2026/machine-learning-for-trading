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
# <a id="online-drift-detection-on-real-validation-streams"></a>
#
# # 真实验证数据流上的在线漂移检测
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中对应章节**：第 26 章第 26.3 节
# **前置知识**：[`01_drift_monitoring`](01_drift_monitoring.ipynb) 中的漂移基础，以及第 25 章的部署验证。
#
# **学习目标**：
# - 在实时误差流上运行两种序贯漂移检测器：一种对预测误差做双窗口均值偏移检验，
#   另一种参照漂移检测方法，监测预测表现不佳的交易日
#   （下称“不良日”）出现的频率。
# - 用校准期的数据设定各检测器的灵敏度，
#   在监测期开始前确定告警条件。
# - 将每次告警与独立衡量市场动荡程度的指标对照，以便判断成簇出现的告警
#   是否反映了市场条件变化，而非模型退化。
# - 衡量各检测器的告警比市场动荡期提前或滞后了多久，并保留正负号，
#   因为告警过早和过晚是两种不同的失误。
#
# *序贯*检测器每次读取一个观测值，随即判断迄今观察到的数据是否仍与校准时的数据流相似。
# 生产环境中的监测正是这样进行的：每天都要做出判断，
# 而且没有第二份样本
# 可供对照。
#
# 这里使用的是真实数据流。`us_equities_panel` 保存了线性模型参数网格中各配置在验证集上的预测，
# 因此本笔记本跟踪其中两种配置，观察一整个日历年，
# 考察检测器会多次还是偶尔向交易团队提示误差流正在变化。
# 整个过程均不读取留出集窗口的数据。

# %%
# 中文说明
# 真实验证数据流上的在线漂移检测：用序贯检测器监测一年的预测误差。
"""Online Drift Detection on Real Validation Streams: sequential detectors over a year of prediction error."""

# %% [markdown]
# <a id="settings"></a>
#
# ## 参数设置
#
# **监测对象。** `VALIDATION_START` 和 `VALIDATION_END` 界定检测器运行的一年，
# `CALIBRATION_DAYS` 将其分为两段：第一段用于校准各检测器，期间不发出告警，
# 其余时间用于监测。如果用监测数据本身做校准，检测器就会有机会
# 适应本应检出的偏移。一个季度有六十三个交易日，
# 足以使不良日比例的均值趋于稳定。
#
# `OLS_CONFIG` 和 `RIDGE_CONFIG` 用注册表中保存的名称指定案例研究线性模型网格中的两种配置，
# 而不用预测哈希值。哈希值用于按内容寻址，每次重新拟合案例模型时都会变化，
# 配置名称则保持不变。这里选用一种无惩罚的拟合和一种强惩罚的拟合，
# 以确保两条误差流确实不同。网格中相邻惩罚强度产生的预测值
# 精确到小数点后五位仍然相同；在两条相同的数据流上比较检测器行为，
# 看似能得出结果，实则只是假象。
# 下文用断言检查两条流确实不同。
#
# **股票池的构成。** `TOP_N_LIQUID` 保留成交最活跃的股票。排名依据监测窗口前一年的数据，
# 因此不使用窗口内的任何信息。
# `MIN_ASSETS_PER_DATE` 规定了每天至少要有多少只股票，其横截面统计量才有意义：
# 如果只有两三只股票，受计算方式所限，每日秩相关系数只能是正一或负一，
# 此时检测器报告的结果只反映了数据表连接后
# 碰巧剩下多少只股票。
#
# **各检测器的灵敏度。** `ADWIN_WINDOW` 设定均值偏移检测器的两个窗口各包含多少个交易日，
# `ADWIN_SENSITIVITY` 设定两个窗口的均值至少要相差多少个合并标准误才触发告警，
# `ADWIN_COOLDOWN` 设定告警后保持静默的时长，
# 使一次持续偏移只触发一次告警，避免连续告警。
#
# `DDM_MIN_SAMPLES` 规定不良日监测器至少要观察多少个交易日才会告警。
# `DDM_WARNING_SIGMA` 和 `DDM_DRIFT_SIGMA` 分别规定当前不良日比例须比观测到的最低比例
# 高出多少个标准误，才会发出预警或判定漂移。两个标准误是这组阈值的常规取值。
# 与所有每日重复的检验一样，单凭随机波动就足以经常触发告警，
# 因此这些告警应列入待核查清单，不能直接视为结论。
#
# `BAD_DAY_MARGIN` 和 `BAD_DAY_FLOOR` 决定哪些交易日算作不良日。判定时取以下两项中
# 较严格的标准：当天超过一半的方向预测出错，或当天的方向错误率比校准期平均值
# 高出指定幅度。之所以给阈值设定下限，是因为如果模型在校准期内就已经错多对少，
# 那么它原本可能给自己定下一个表现原地踏步也能达到的标准。
#
# **市场动荡的代理指标。** `STRESS_VOL_WINDOW` 是计算滚动波动率的窗口宽度，
# `STRESS_QUANTILE` 指定波动率在校准年度分布中的分位点，超过该水平就视为市场动荡。
# 用前一年的数据校准阈值并将其固定，才能识别监测年度内发生的动荡事件，
# 而不只是换一种方式描述该年度本身。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
VALIDATION_START = "2015-01-01"
VALIDATION_END = "2015-12-31"
CALIBRATION_DAYS = 63
OLS_CONFIG = "ols"
RIDGE_CONFIG = "ridge_a1000000.0"
TOP_N_LIQUID = 200
MIN_ASSETS_PER_DATE = 10
ADWIN_WINDOW = 21
ADWIN_SENSITIVITY = 1.4
ADWIN_COOLDOWN = 21
DDM_MIN_SAMPLES = 20
DDM_WARNING_SIGMA = 1.5
DDM_DRIFT_SIGMA = 2.0
BAD_DAY_MARGIN = 0.01
BAD_DAY_FLOOR = 0.52
STRESS_VOL_WINDOW = 21
STRESS_QUANTILE = 0.80
TRADING_DAYS_PER_YEAR = 252
MIN_MONITORED_SESSIONS = 240

# %%
import math
import warnings
from dataclasses import dataclass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

# 只忽略指定类别的警告：如果不加限定地忽略警告，读者需要看到的收敛警告和数值计算警告
# 也会被隐藏。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

DETECTOR_MEAN_SHIFT = "Two-window mean shift"
DETECTOR_BAD_DAY = "Bad-day frequency"

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"

# 两条数据流始终按配置标注，因此图例和检测器汇总表中对应的行
# 使用相同的名称。
MODEL_OLS = f"linear/{OLS_CONFIG}"
MODEL_RIDGE = f"linear/{RIDGE_CONFIG}"

# 显示文字：真实验证数据流上的在线漂移检测
print("Online Drift Detection on Real Validation Streams")
print("=" * 60)

# %% [markdown]
# <a id="1-build-a-real-chronological-error-stream"></a>
#
# ## 1. 按时间顺序构建真实误差流
#
# 数据流仅包含前一年流动性最好的 200 只股票，
# 使检测器的表现反映实际交易中可能采用的股票池，
# 而非整个研究面板。


# %%
def get_liquid_universe(top_n: int) -> pl.DataFrame:
    # 中文说明
    # 按监测年度前一年的平均美元成交额排名，取前 *top_n* 只股票。
    """The *top_n* names by average dollar volume over the year before the monitored one."""
    from data import load_us_equities

    ranking_end = pd.Timestamp(VALIDATION_START) - pd.Timedelta(days=1)
    ranking_start = ranking_end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    # 在排名窗口之前多取一段历史数据，使窗口起点就有足够的数据计算滚动均值。
    load_start = ranking_start - pd.Timedelta(days=90)
    prices = load_us_equities(
        start_date=load_start.date().isoformat(), end_date=ranking_end.date().isoformat()
    )
    return (
        prices.lazy()
        .sort("symbol", "timestamp")
        .with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))
        .with_columns(
            pl.col("dollar_volume")
            .rolling_mean(STRESS_VOL_WINDOW)
            .over("symbol")
            .alias("avg_dollar_volume")
        )
        .filter(
            (pl.col("timestamp") >= pl.lit(ranking_start.date()))
            & (pl.col("timestamp") <= pl.lit(ranking_end.date()))
        )
        .group_by("symbol")
        .agg(pl.col("avg_dollar_volume").mean().alias("mean_dollar_volume"))
        .sort("mean_dollar_volume", descending=True)
        .head(top_n)
        .select("symbol")
        .collect()
    )


# %% [markdown]
# <a id="look-up-each-configurations-predictions-in-the-registry"></a>
#
# ### 在注册表中查找各配置的预测结果
#
# 注册表根据生成预测集的内容计算哈希值，并用它定位预测集，因此即使配置未变，
# 每次重新拟合案例模型时哈希值也会变化。配置名称在重新拟合后保持稳定，
# 所以本笔记本固定使用配置名称，再据此查找哈希值。


# %%
def resolve_prediction_hash(config_name: str) -> str:
    # 中文说明
    # 注册表中某个线性模型配置对应的验证集预测哈希值。
    """The validation prediction hash the registry holds for one linear configuration."""
    import sqlite3

    with sqlite3.connect(REGISTRY_DB) as conn:
        found = conn.execute(
            "SELECT ps.prediction_hash FROM training_runs tr "
            "JOIN prediction_sets ps ON tr.training_hash = ps.training_hash "
            "WHERE tr.family = 'linear' AND tr.label = ? AND tr.config_name = ? "
            "AND ps.split = 'validation' ORDER BY tr.created_at DESC LIMIT 1",
            (PRIMARY_LABEL, config_name),
        ).fetchone()
    if found is None:
        raise RuntimeError(
            f"{CASE_STUDY_ID} has no validation prediction set for linear/{config_name} "
            f"on {PRIMARY_LABEL}."
        )
    prediction_hash = str(found[0])
    if not (
        CASE_DIR / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
    ).exists():
        raise RuntimeError(
            f"linear/{config_name} is registered as {prediction_hash} but its predictions "
            "have not been written to disk."
        )
    return prediction_hash


# %% [markdown]
# <a id="load-predictions-from-a-content-addressed-hash"></a>
#
# ### 通过内容寻址哈希值加载预测结果


# %%
def _load_predictions_from_hash(run_hash: str, model_label: str) -> pl.LazyFrame:
    # 中文说明
    # 使用注册表的标准加载器，根据运行哈希值加载预测结果。
    """Load predictions from a run hash using the canonical registry loader."""
    from case_studies.utils.registry import read_predictions

    df = read_predictions(CASE_STUDY_ID, run_hash)
    return df.lazy().select(
        pl.col("timestamp").cast(pl.Date).alias("timestamp"),
        pl.col("symbol"),
        pl.col("y_score").alias("score"),
        pl.col("y_true").alias("actual"),
        pl.lit(model_label).alias("model"),
    )


# %% [markdown]
# <a id="assemble-the-prediction-stream"></a>
#
# ### 组装预测流
#
# 将两种配置的预测结果纵向合并为一个数据框，只保留监测年度内属于高流动性股票池的记录，
# 并按配置标注。
#
# 返回数据前先做两项检查，避免比较表面正常、实际却没有意义。
# 第一项检查确保筛选后两种配置都有数据：如果日期筛选或与股票池的连接把某条流清空，
# 就不会留下相应的分组可供检查。如果只检查剩余分组，检查仍会通过，
# 但笔记本中仅存的模型已经没有比较对象。
# 第二项检查关注股票覆盖面。下文每个检测器读取的统计量都根据当天有报价的股票做横截面计算。
# 即使一条流覆盖全年每个交易日，每天也可能只有寥寥几只股票，
# 所以仅凭交易日覆盖情况，无法确定这些统计量
# 是否有意义。


# %%
def load_validation_predictions() -> pl.DataFrame:
    liquid_universe = get_liquid_universe(TOP_N_LIQUID).lazy()
    start_date = pd.Timestamp(VALIDATION_START).date()
    end_date = pd.Timestamp(VALIDATION_END).date()
    date_filter = (pl.col("timestamp") >= pl.lit(start_date)) & (
        pl.col("timestamp") <= pl.lit(end_date)
    )

    streams = [
        _load_predictions_from_hash(resolve_prediction_hash(config_name), model_name)
        .filter(date_filter)
        .join(liquid_universe, on="symbol", how="inner")
        for config_name, model_name in ((OLS_CONFIG, MODEL_OLS), (RIDGE_CONFIG, MODEL_RIDGE))
    ]
    stream = pl.concat(streams).collect().sort(["model", "timestamp", "symbol"])
    present = set(stream["model"].unique().to_list())
    if present != {MODEL_OLS, MODEL_RIDGE}:
        raise ValueError(
            f"Expected both prediction streams, got {sorted(present)}. The date filter "
            f"or the liquid-universe join removed one entirely."
        )
    breadth = stream.group_by(["model", "timestamp"]).agg(
        pl.col("symbol").n_unique().alias("n_assets")
    )

    if breadth["n_assets"].min() < MIN_ASSETS_PER_DATE:
        worst = breadth.sort("n_assets").row(0, named=True)
        raise ValueError(
            f"{worst['model']} carries {worst['n_assets']} assets on "
            f"{worst['timestamp']:%Y-%m-%d}, below the {MIN_ASSETS_PER_DATE} a "
            f"cross-sectional statistic needs. The prediction streams and the liquid "
            f"universe they are joined to are not covering the same names."
        )
    return stream


# %%
validation_predictions = load_validation_predictions()
validation_predictions.group_by("model").len()

# %% [markdown]
# <a id="confirm-both-streams-cover-the-same-year"></a>
#
# ### 确认两条数据流覆盖同一年
#
# 如果两种检测器使用不同的日期范围，就无法有效比较。这些断言确保两条数据流
# 起止日期一致，并从头到尾覆盖一个完整的交易年度。
# 对美股而言，一个交易年度约有 252 个交易日。

# %%
coverage = validation_predictions.group_by("model").agg(
    pl.min("timestamp").alias("start"),
    pl.max("timestamp").alias("end"),
    pl.n_unique("timestamp").alias("sessions"),
)
assert coverage.get_column("start").n_unique() == 1
assert coverage.get_column("end").n_unique() == 1
assert coverage.get_column("sessions").min() >= MIN_MONITORED_SESSIONS
observed_start = pd.Timestamp(coverage.get_column("start").item(0))
observed_end = pd.Timestamp(coverage.get_column("end").item(0))
assert observed_start.year == pd.Timestamp(VALIDATION_START).year
assert observed_end >= pd.Timestamp(VALIDATION_END) - pd.Timedelta(days=7)
coverage

# %% [markdown]
# <a id="date-each-error-by-when-the-desk-could-have-known-it"></a>
#
# ### 按交易团队最早能获知误差的日期标记每个误差
#
# 一个交易日做出的预测要用下一个交易日的收益率来评估，因此直到下一个交易日收盘，
# 才知道预测误差。如果把误差记在做出预测的当天，每次告警都会比交易团队实际能够
# 发出告警的时间早一个交易日，笔记本后续对领先或滞后时间的度量
# 也会带上这一偏差。因此，每个误差都顺延到实际结果可知的交易日，
# 下文所有统计量均以该日期为索引。

# %%
from data import load_us_equities

availability_end = (pd.Timestamp(VALIDATION_END) + pd.Timedelta(days=7)).date().isoformat()
sessions = (
    load_us_equities(start_date=VALIDATION_START, end_date=availability_end)
    .select(pl.col("timestamp").cast(pl.Date))
    .unique()
    .sort("timestamp")
)
availability = (
    sessions.rename({"timestamp": "prediction_timestamp"})
    .with_columns(timestamp=pl.col("prediction_timestamp").shift(-1))
    .drop_nulls("timestamp")
)
daily_errors = (
    validation_predictions.group_by(["model", "timestamp"])
    .agg(
        ((pl.col("actual") - pl.col("score")) ** 2).mean().alias("mse"),
        ((pl.col("score") * pl.col("actual")) <= 0).mean().alias("direction_error_rate"),
        pl.corr("score", "actual").alias("ic"),
        pl.len().alias("n_assets"),
    )
    .sort(["model", "timestamp"])
    .rename({"timestamp": "prediction_timestamp"})
    .join(availability, on="prediction_timestamp", how="inner")
    .to_pandas()
)
daily_errors["timestamp"] = pd.to_datetime(daily_errors["timestamp"])
daily_errors["prediction_timestamp"] = pd.to_datetime(daily_errors["prediction_timestamp"])
assert (daily_errors["timestamp"] > daily_errors["prediction_timestamp"]).all()
daily_errors.head()

# %% [markdown]
# <a id="confirm-the-two-configurations-produce-different-streams"></a>
#
# ### 确认两种配置产生不同的数据流
#
# 如果两个模型产生相同的数据流，比较检测器在两条流上的表现就没有意义。
# 收缩强度连续变化，而网格中相邻惩罚强度产生的预测值精确到小数点后好几位仍然相同，
# 因此两种配置在注册表里可以是两条不同的记录，实际上却对应同一条流。
# 这里检查的是频率监测器用来判定不良日的方向错误率：在所监测的交易日中，
# 必须有相当一部分日期的错误率因配置而异。

# %%
_paired = daily_errors.pivot(
    index="timestamp", columns="model", values="direction_error_rate"
).dropna()
_sessions_differing = int((_paired[MODEL_OLS] != _paired[MODEL_RIDGE]).sum())
assert _sessions_differing >= len(_paired) // 2, (
    f"{MODEL_OLS} and {MODEL_RIDGE} disagree on only {_sessions_differing} of "
    f"{len(_paired)} sessions. They are one stream under two names, and any difference "
    "the detectors report between them is an artifact."
)
# 显示文字：两种配置用于判定不良日的错误率有 `{_sessions_differing}` 天不同，共监测 `{len(_paired)}` 个交易日；相关系数为 `{_paired[MODEL_OLS].corr(_paired[MODEL_RIDGE]):.3f}`
print(
    f"Bad-day rates differ on {_sessions_differing} of {len(_paired)} monitored sessions; "
    f"correlation {_paired[MODEL_OLS].corr(_paired[MODEL_RIDGE]):.3f}"
)

# %% [markdown]
# <a id="2-measure-how-turbulent-the-market-was-independently-of-the-model"></a>
#
# ## 2. 独立于模型衡量市场动荡程度
#
# 实盘交易没有标签指明市场条件何时变化，因此无法用这样的标签核验告警。
# 可以利用的是反映市场本身的指标。这里每天取高流动性股票池内各股收益率的中位数，
# 再计算这一序列的滚动标准差并年化。
# 当整个横截面的股票开始出现更大幅度的波动时，该指标就会上升。
#
# 区分动荡期与常态期的阈值在监测年度开始前就已固定，
# 取前一年指标分布的一个高分位数。预先固定阈值，划出的动荡期才有事件意义：
# 如果按监测年度自身的分位数设定阈值，那么无论当年发生什么，
# 总有相同比例的时间会被划为动荡期。

# %%
market_history = (
    load_us_equities(
        start_date=(pd.Timestamp(VALIDATION_START) - pd.DateOffset(years=1) - pd.Timedelta(days=60))
        .date()
        .isoformat(),
        end_date=VALIDATION_END,
    )
    .sort("symbol", "timestamp")
    .with_columns(returns=pl.col("adj_close").pct_change().over("symbol"))
    .drop_nulls("returns")
    .select(pl.col("timestamp").cast(pl.Date).alias("timestamp"), "symbol", "returns")
    .join(get_liquid_universe(TOP_N_LIQUID), on="symbol", how="inner")
    .group_by("timestamp")
    .agg(pl.col("returns").median().alias("market_return"), pl.len().alias("n_assets"))
    .sort("timestamp")
    .to_pandas()
)
market_history["timestamp"] = pd.to_datetime(market_history["timestamp"])
ROLLING_VOL = f"rolling_vol_{STRESS_VOL_WINDOW}d"
market_history[ROLLING_VOL] = market_history["market_return"].rolling(
    STRESS_VOL_WINDOW, min_periods=STRESS_VOL_WINDOW
).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
CALIBRATION_YEAR = pd.Timestamp(VALIDATION_START).year - 1
MONITORED_YEAR = pd.Timestamp(VALIDATION_START).year
calibration_market = market_history[market_history["timestamp"].dt.year == CALIBRATION_YEAR]
stress_threshold = calibration_market[ROLLING_VOL].quantile(STRESS_QUANTILE)
market_history["stress_regime"] = market_history[ROLLING_VOL] >= stress_threshold
market_history["stress_start"] = market_history["stress_regime"] & ~market_history[
    "stress_regime"
].shift(fill_value=False)
monitored_market = market_history[market_history["timestamp"].dt.year == MONITORED_YEAR].copy()
stress_starts = monitored_market.loc[monitored_market["stress_start"], "timestamp"].tolist()

# 显示文字：根据 `{CALIBRATION_YEAR}` 年数据校准的动荡阈值：`{stress_threshold:.1%}`（`{STRESS_VOL_WINDOW}` 个交易日的年化波动率）
print(
    f"Turbulence threshold, calibrated on {CALIBRATION_YEAR}: {stress_threshold:.1%} "
    f"annualized {STRESS_VOL_WINDOW}-session volatility"
)
# 显示文字：各动荡期的开始日期：
print("Turbulent episodes begin on:", [d.date() for d in stress_starts])

# %% [markdown]
# <a id="3-two-sequential-detectors"></a>
#
# ## 3. 两种序贯检测器
#
# 下面完整写出两种检测器的实现，以便看清各自实际检验的是什么。
# 生产系统通常会采用库中的实现，两者的计算过程相同，
# 而且这里的代码很短，便于阅读。
#
# 两种检测器从同一条流中考察不同的问题。第一种监测误差的*大小*：
# 它维护两个相邻窗口，当两者的均值之差超出抽样噪声所能解释的范围时便发出告警。
# 第二种监测不良日出现的*频率*：它持续计算表现差于固定标准的交易日所占的累计比例，
# 当这一比例比历史最低值高出超过规定数量的标准误时，便发出告警。
# 如果模型在少数几天的误差增大，就会触发第一种检测器；
# 如果模型在许多交易日都稍微更容易出错，就会触发第二种。


# %%
class TwoWindowMeanShift:
    # 中文说明
    # 当数据流中两个相邻窗口的均值出现偏移时发出告警。
    #
    # 将每个观测值追加到滚动历史记录中。两个窗口都填满后，
    # 检测器用均值之差的合并标准误来衡量差异大小，
    # 所用统计量与双样本 t 检验相同。告警后，检测器在
    # *cooldown_days* 期间保持静默，因此一次持续偏移只触发一次告警，
    # 不会随着受偏移影响的数据逐步进入并移出窗口而连续告警。
    """Alerts when two adjacent windows of the stream have separated means.

    Each observation is appended to a rolling history. Once there are two full windows
    the detector compares their means against the pooled standard error of that
    difference, which is the same statistic a two-sample t-test uses. After an alert it
    stays quiet for *cooldown_days*, so one sustained shift produces one alert instead of
    a run of them while the shift walks through the windows.
    """

    def __init__(
        self,
        window_size: int = ADWIN_WINDOW,
        sensitivity: float = ADWIN_SENSITIVITY,
        cooldown_days: int = ADWIN_COOLDOWN,
    ):
        self.window_size = window_size
        self.sensitivity = sensitivity
        self.cooldown_days = cooldown_days
        self.window: list[float] = []
        self.cooldown_remaining = 0

    def update(self, value: float) -> bool:
        self.window.append(float(value))
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return False
        if len(self.window) < self.window_size * 2:
            return False

        recent = np.asarray(self.window[-self.window_size :], dtype=float)
        prior = np.asarray(self.window[-self.window_size * 2 : -self.window_size], dtype=float)
        pooled = np.sqrt(prior.var(ddof=1) / len(prior) + recent.var(ddof=1) / len(recent) + 1e-12)
        if pooled == 0:
            return False
        stat = abs(recent.mean() - prior.mean()) / pooled
        if stat >= self.sensitivity:
            self.cooldown_remaining = self.cooldown_days
            return True
        return False


# %% [markdown]
# <a id="the-bad-day-frequency-monitor"></a>
#
# ### 不良日频率监测器
#
# 这里采用 Gama 等人提出的漂移检测方法。该方法原本面向每次读取一个带标签样本的分类器。
# 这里每次读取一个交易日的数据，
# 二元结果表示当天是否为不良日。
#
# 该方法记录历次观测中错误率与标准误之和的最低值，将其视为数据流表现最佳时的基准，
# 并据此比较当前错误率。随着交易日不断累积，标准误逐渐缩小，
# 因此对于相同的错误率绝对增幅，在数据流后期比在早期更容易达到显著水平。
# 这正是所期望的特性：第一个月出现的一段异常表现，
# 其证据力度弱于第六个月出现的同样一段异常表现。


# %%
class BadDayFrequencyMonitor:
    # 中文说明
    # 当不良日的累计占比高出自身历史最佳水平时发出告警。
    """Alerts when the running share of bad sessions rises above its own best level."""

    def __init__(
        self,
        min_samples: int = DDM_MIN_SAMPLES,
        warning_level: float = DDM_WARNING_SIGMA,
        drift_level: float = DDM_DRIFT_SIGMA,
    ):
        self.min_samples = min_samples
        self.warning_level = warning_level
        self.drift_level = drift_level
        self.reset()

    def reset(self) -> None:
        self.n_samples = 0
        self.n_errors = 0
        self.p_min = float("inf")
        self.s_min = float("inf")

    def update(self, error: bool) -> str:
        self.n_samples += 1
        self.n_errors += int(error)
        if self.n_samples < self.min_samples:
            return "normal"

        p = self.n_errors / self.n_samples
        s = math.sqrt(max(p * (1 - p) / self.n_samples, 1e-12))
        if p + s < self.p_min + self.s_min:
            self.p_min, self.s_min = p, s

        if p + s >= self.p_min + self.drift_level * self.s_min:
            return "drift"
        if p + s >= self.p_min + self.warning_level * self.s_min:
            return "warning"
        return "normal"


# %% [markdown]
# <a id="detector-summary-record"></a>
#
# ### 检测器汇总记录


# %%
@dataclass
class DetectorSummary:
    model: str
    detector: str
    alert_count: int
    first_alert: str | None
    median_lag_days: float | None


# %% [markdown]
# <a id="measure-signed-leadlag-of-alerts-vs-stress-regimes"></a>
#
# ### 衡量告警相对市场承压期的领先或滞后时间，并保留正负号
#
# 时差为正表示承压事件发生在告警之后（检测器领先于市场状态变化）；
# 时差为负表示告警发出时，市场已经进入承压期。
# 取绝对距离会掩盖这一先后关系。


# %%
def nearest_stress_lag(
    alert_dates: list[pd.Timestamp], stress_dates: list[pd.Timestamp]
) -> float | None:
    if not alert_dates or not stress_dates:
        return None
    lags: list[int] = []
    for alert_date in alert_dates:
        nearest_stress = min(
            stress_dates, key=lambda stress_date: abs((alert_date - stress_date).days)
        )
        # Signed: positive => stress occurred AFTER alert (detector led);
        # negative => alert fired AFTER stress started (detector lagged).
        lags.append((nearest_stress - alert_date).days)
    return float(np.median(lags)) if lags else None


# %% [markdown]
# <a id="run-both-detectors-on-each-model-stream"></a>
#
# ### 在每个模型的数据流上运行两种检测器


# %%
def run_adwin_stream(
    model_name: str, calibration: pd.DataFrame, monitoring: pd.DataFrame
) -> tuple[list[pd.Timestamp], list[dict[str, object]]]:
    detector = TwoWindowMeanShift()
    for row in calibration.itertuples(index=False):
        detector.update(float(row.mse))
    dates: list[pd.Timestamp] = []
    alerts: list[dict[str, object]] = []
    for row in monitoring.itertuples(index=False):
        if detector.update(float(row.mse)):
            dates.append(row.timestamp)
            alerts.append(
                {
                    "timestamp": row.timestamp,
                    "model": model_name,
                    "detector": DETECTOR_MEAN_SHIFT,
                    "value": row.mse,
                }
            )
    return dates, alerts


# %%
def run_ddm_stream(
    model_name: str,
    calibration: pd.DataFrame,
    monitoring: pd.DataFrame,
) -> tuple[list[pd.Timestamp], list[dict[str, object]]]:
    threshold = max(calibration["direction_error_rate"].mean() + BAD_DAY_MARGIN, BAD_DAY_FLOOR)
    detector = BadDayFrequencyMonitor()
    for row in calibration.itertuples(index=False):
        detector.update(bool(row.direction_error_rate > threshold))
    dates: list[pd.Timestamp] = []
    alerts: list[dict[str, object]] = []
    for row in monitoring.itertuples(index=False):
        status = detector.update(bool(row.direction_error_rate > threshold))
        if status == "drift":
            dates.append(row.timestamp)
            alerts.append(
                {
                    "timestamp": row.timestamp,
                    "model": model_name,
                    "detector": DETECTOR_BAD_DAY,
                    "value": row.direction_error_rate,
                }
            )
            detector.reset()
    return dates, alerts


# %%
def run_detectors(daily_errors, stress_starts):
    # 中文说明
    # 在每个模型的误差流上运行两种检测器。
    """Run both detectors over each model's error stream."""
    detector_records: list[DetectorSummary] = []
    alert_history: list[dict[str, object]] = []

    for model_name, model_frame in daily_errors.groupby("model"):
        model_frame = model_frame.sort_values("timestamp").reset_index(drop=True)
        calibration = model_frame.iloc[:CALIBRATION_DAYS]
        monitoring = model_frame.iloc[CALIBRATION_DAYS:]
        assert len(calibration) == CALIBRATION_DAYS and not monitoring.empty
        adwin_dates, adwin_alerts = run_adwin_stream(model_name, calibration, monitoring)
        ddm_drift_dates, ddm_alerts = run_ddm_stream(model_name, calibration, monitoring)
        alert_history.extend(adwin_alerts + ddm_alerts)

        detector_records.extend(
            [
                DetectorSummary(
                    model=model_name,
                    detector=DETECTOR_MEAN_SHIFT,
                    alert_count=len(adwin_dates),
                    first_alert=adwin_dates[0].date().isoformat() if adwin_dates else None,
                    median_lag_days=nearest_stress_lag(adwin_dates, stress_starts),
                ),
                DetectorSummary(
                    model=model_name,
                    detector=DETECTOR_BAD_DAY,
                    alert_count=len(ddm_drift_dates),
                    first_alert=ddm_drift_dates[0].date().isoformat() if ddm_drift_dates else None,
                    median_lag_days=nearest_stress_lag(ddm_drift_dates, stress_starts),
                ),
            ]
        )

    return detector_records, alert_history


# %%
detector_records, alert_history = run_detectors(daily_errors, stress_starts)
detector_table = pd.DataFrame([record.__dict__ for record in detector_records])
detector_table

# %% [markdown]
# 表中每行对应一种配置与一个检测器的组合。`alert_count` 是检测器在监测期各交易日
# 发出的告警总数，`first_alert` 是首次告警的日期，
# `median_lag_days` 是各次告警与最近动荡期起点之间时差的中位数：
# 正值表示动荡期在告警之后开始，负值表示告警发出时
# 动荡期已经开始。
#
# 两种检测器从同一条数据流中读取不同的信息，因此不能把各自的告警次数当作评分来比较。
# 发出更多告警只说明检测器更灵敏，并不说明它更好。两者的区别在于它们挑出了哪些交易日，
# 以及这些交易日是否值得交易团队关注。

# %% [markdown]
# <a id="4-read-the-alerts-against-the-market"></a>
#
# ## 4. 结合市场表现解读告警
#
# 四幅子图共用时间轴，便于将每次告警与当天的市场表现对照。
# 左上图显示市场动荡指标，右上图和左下图分别显示两种检测器读取的指标，
# 右下图显示告警累计次数，因此告警集中出现时曲线呈阶梯状上升，
# 没有告警时则保持水平。

# %%
alert_frame = pd.DataFrame(alert_history)
if not alert_frame.empty:
    alert_frame["timestamp"] = pd.to_datetime(alert_frame["timestamp"])

fig, axes = plt.subplots(
    2, 2, figsize=FIGSIZE["dashboard_2x2"], sharex="col", constrained_layout=True
)

ax1 = axes[0, 0]
ax1.plot(
    monitored_market["timestamp"],
    monitored_market[ROLLING_VOL],
    color=COLORS["blue"],
    linewidth=2,
)
ax1.axhline(
    stress_threshold,
    color=COLORS["neutral"],
    linestyle="--",
    linewidth=1,
    label=f"{CALIBRATION_YEAR} threshold",
)
for stress_date in stress_starts:
    ax1.axvline(stress_date, color=COLORS["negative"], linestyle=":", alpha=0.7)
# 显示文字：市场波动率与动荡阈值对照
# 显示文字：按 `{STRESS_VOL_WINDOW}` 个交易日计算并年化，点线标示动荡期起点
add_message_title(
    ax1,
    "Market volatility against the turbulence threshold",
    subtitle=f"{STRESS_VOL_WINDOW}-session, annualized; episode starts dotted",
)
# 显示文字：`{STRESS_VOL_WINDOW}` 个交易日的年化波动率 (%)
ax1.set_ylabel(f"{STRESS_VOL_WINDOW}-session annualized volatility (%)")
format_pct_axis(ax1)
ax1.legend()

# 两种配置的误差流高度重合，因此第二条曲线用较细的半透明线绘制；
# 如果线宽相同，它就会盖住第一条曲线。
MODEL_STYLE = {
    MODEL_OLS: {"color": COLORS["blue"], "linewidth": 1.8, "alpha": 1.0},
    MODEL_RIDGE: {"color": COLORS["amber"], "linewidth": 1.0, "alpha": 0.85},
}

ax2 = axes[0, 1]
for model_name, style in MODEL_STYLE.items():
    model_frame = daily_errors[daily_errors["model"] == model_name]
    ax2.plot(model_frame["timestamp"], model_frame["mse"], label=model_name, **style)
if not alert_frame.empty:
    adwin_alerts = alert_frame[alert_frame["detector"] == DETECTOR_MEAN_SHIFT]
    for _, row in adwin_alerts.iterrows():
        ax2.axvline(row["timestamp"], color=COLORS["neutral"], linestyle=":", alpha=0.25)
# 显示文字：两种配置的每日均方误差
# 显示文字：点线标示均值偏移告警
add_message_title(
    ax2,
    "Daily mean squared error, both configurations",
    subtitle="Mean-shift alerts dotted",
)
ax2.set_ylabel("MSE")
ax2.legend()

ax3 = axes[1, 0]
for model_name, style in MODEL_STYLE.items():
    model_frame = daily_errors[daily_errors["model"] == model_name]
    ax3.plot(
        model_frame["timestamp"],
        model_frame["direction_error_rate"],
        label=model_name,
        **style,
    )
# 显示文字：不良日判定阈值的下限
ax3.axhline(
    BAD_DAY_FLOOR, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Bad-day floor"
)
# 显示文字：两种配置的每日方向预测错误率
# 显示文字：虚线标示不良日判定阈值的下限
add_message_title(
    ax3,
    "Daily directional error rate, both configurations",
    subtitle="Bad-day floor dashed",
)
# 显示文字：方向预测错误率 (%)
ax3.set_ylabel("Direction error rate (%)")
# 显示文字：目标值可知日期
ax3.set_xlabel("Target-availability date")
format_pct_axis(ax3)
ax3.legend()

ax4 = axes[1, 1]
if not alert_frame.empty:
    cumulative = (
        alert_frame.groupby(["timestamp", "model", "detector"]).size().rename("count").reset_index()
    )
    # 用颜色区分检测器，用线型区分配置。这里不宜用四种颜色：
    # 在当前图幅下，调色板中的两种深色难以分辨，
    # 而且四条曲线中有两条的告警日期几乎相同。
    detector_color = {
        DETECTOR_MEAN_SHIFT: COLORS["blue"],
        DETECTOR_BAD_DAY: COLORS["copper"],
    }
    # 第二条曲线用较粗的长虚线绘制：两条均值偏移曲线几乎都在相同的交易日告警，
    # 如果用细短虚线覆盖同样粗细的实线，就无法分辨。
    model_style = {
        MODEL_OLS: {"linestyle": "-", "linewidth": 1.6},
        MODEL_RIDGE: {"linestyle": (0, (7, 4)), "linewidth": 2.6},
    }
    for (model_name, detector_name), series_frame in cumulative.groupby(["model", "detector"]):
        series_frame = series_frame.sort_values("timestamp")
        ax4.step(
            series_frame["timestamp"],
            series_frame["count"].cumsum(),
            where="post",
            label=f"{model_name} / {detector_name}",
            color=detector_color[detector_name],
            **model_style[model_name],
        )
# 显示文字：按配置和检测器统计的累计告警次数
# 显示文字：每次告警上升一级
add_message_title(
    ax4,
    "Cumulative alerts by configuration and detector",
    subtitle="One step per alert",
)
# 显示文字：告警次数
ax4.set_ylabel("Alert count")
ax4.set_xlabel("Target-availability date")
ax4.legend(fontsize=8)

for ax in axes.flat:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

# 显示文字：监测年度的检测器仪表板，含四幅子图。左上图显示年化滚动市场波动率，水平虚线标示阈值，竖直点线标示各动荡期的起点。右上图显示两种配置的每日均方误差，浅色竖直点线标示每次均值偏移告警。左下图将两种配置的每日方向预测错误率与虚线标示的不良日判定阈值下限对照。右下图用四条阶梯曲线表示累计告警次数，以颜色区分检测器，以线型区分配置。
show_with_alt(
    fig,
    "Four-panel detector dashboard over the monitored year. Top left: annualized rolling "
    "market volatility with a dashed horizontal threshold and dotted vertical lines where a "
    "turbulent episode begins. Top right: daily mean squared error for both configurations, "
    "with faint dotted verticals at each mean-shift alert. Bottom left: daily directional "
    "error rate for both configurations against a dashed bad-day floor. Bottom right: four "
    "step curves of cumulative alert count, coloured by detector and dashed by "
    "configuration.",
)

# %% [markdown]
# 交易团队由此得到一份按日期排列的清单：哪个交易日、哪种配置触发了哪个检测器，
# 以及当天市场是否异常。这是需要提请进一步核查的事项清单，下一步应当调查，
# 而非直接重新训练模型。告警表明误差流发生了变化，却没有说明是数据出了问题、
# 市场发生了变化，还是模型出现了退化。这三种情况需要不同的应对措施。
#
# 右下图值得再看一遍。颜色区分检测器，线型区分配置，因此如果一对曲线几乎重合，
# 就表明两种配置几乎都在相同的交易日触发了同一个检测器。
# 这缩小了排查范围：两个模型共同观察到的某个因素发生了变化。
# 仅凭这一点还无法确定究竟是什么变了，也不能排除两个模型同时退化的可能；
# 用相同特征和相同历史数据拟合的两个模型，确实可能同时退化。
#
# 对照波动率图解读告警时，也要同样谨慎。告警集中出现在动荡期，
# 表示误差流与市场条件在同一时期发生了变化。时间上的重合不能说明因果关系，
# 但它提示我们，在追问模型是否失效之前，应先检查策略的头寸规模
# 是否适合当时的市场条件。如果告警集中出现在平静期，就可以排除一种可能的解释，
# 但其他解释仍然成立，因为波动率代理指标只能反映市场波动幅度，看不到特征与收益率之间关系的变化。
#
# 这两种读图方式都不足以做出诊断。清单能帮助团队确定检查的先后顺序。
# 具体检查见其他笔记本：[`01_drift_monitoring`](01_drift_monitoring.ipynb) 检查数据完整性，
# [`03_safe_model_rollout`](03_safe_model_rollout.ipynb) 检验候选模型。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 序贯检测器必须用一段独立于后续评估期的数据来校准。
#    如果校准和监测使用相同的交易日，检测器就可能适应
#    它本应检出的偏移。
# 2. 根据所关注的失效形式选择检测器。双窗口均值偏移检验可以发现误差增大，
#    不良日频率监测器则可以发现模型出错的频率略有上升。
#    同一条流可能只触发其中一种检测器，
#    不能笼统地说哪一种更灵敏。
# 3. 告警本身不能给模型贴上退化标签。如果缺少独立衡量市场表现的指标，
#    就无法区分模型失效和市场变化。
#    这里引入的动荡代理指标，使这种区分成为可能。
# 4. 衡量告警时机时应保留正负号。如果先对告警与最近动荡期之间的时差取绝对值，
#    再求平均，就分不清检测器是在提前预警，还是在事后确认，
#    而衡量告警时机的唯一目的正是区分这两者。
# 5. 确认要比较的两种配置确实产生了不同的数据流。收缩强度连续变化，
#    因此注册表中两种配置产生的预测可能精确到小数点后五位仍然相同。
#    在这样的数据流上比较检测器，就会把噪声当作发现。
#
# **已知局限**
#
# - 市场动荡的代理指标衡量波动率，不能充当市场状态标签。它能说明市场波动幅度增大，
#   却不能说明模型发生了变化；市场状态在低波动环境中发生的转换，
#   它也无法识别。
# - 两种检测器都只在一个股票池上运行了一年。仅凭一年的告警次数无法判断误报率，
#   估计误报率需要多个时期的数据。
# - 领先或滞后时间的计算会将每次告警与其前后最近的动荡期配对，
#   因此即使两者无关，也会得出一个时间差。它描述的是时间上的关系，
#   无法证明检测器是因这次动荡而触发的。
# - 两种检测器都用监测年度的第一季度进行校准。这已是现有交易日数所允许的最短校准期，
#   因此阈值估计带有较大的噪声。
#
# **下一步**：参见 `03_safe_model_rollout`，了解如何使用同一批真实预测结果开展在用模型与候选模型的对照测试，并分阶段上线。
