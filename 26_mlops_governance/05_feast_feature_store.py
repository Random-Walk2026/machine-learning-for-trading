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
# <a id="feature-store-patterns-on-real-case-study-artifacts"></a>
#
# # 用真实案例文件演示特征存储的工作方式
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **对应书中内容**：第 26 章第 26.6 节。
# **预备知识**：熟悉特征工程和第 25 章的部署验证。
#
# **学习目标**：
# - 像特征存储系统一样描述特征表：哪一列标识被描述的实体，哪一列记录特征值对应的时点，以及该值在多长时间内仍可用。
# - 以各特征当时已知的值连接生成训练集，并加入检查，一旦窗口越过不允许模型看到的日期就拒绝构建。
# - 模仿实际在线系统，使用决策时刻所知的最新值，组装相同的特征向量。
# - 度量时间戳规则错位一个交易日时，特征会怎样变化。
#
# **特征存储**是在训练与上线服务两个环节回答同一个问题的组件：这个实体在这一时刻有哪些特征值？训练一次询问数百万个历史时点，实盘系统则只问一个时点，即现在。如果两个答案来自不同代码，计算口径可能逐渐偏离，导致模型训练时看到一组数据，上线后却收到另一组。这叫作**训练与服务偏差（training-serving skew）**，是整个特征存储组件要防范的故障。
#
# 下面不会导入任何特征存储软件。我们直接读取案例研究的 Parquet 文件完成这些任务，从而看清特征存储系统究竟自动化了什么。`05b_feast_live` 通过 Feast 实现同一套流程。

# %%
# 中文说明
# 用真实案例文件演示特征存储：按时点连接、截至指定时刻的特征服务，以及二者之间的偏差。
"""Feature Store Patterns on Real Case-Study Artifacts: point-in-time joins, as-of serving, and the skew between them."""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `TRAINING_START`、`TRAINING_END` 和 `AS_OF_DATE` 为两次检索设定边界，分别对应离线训练窗口与实盘系统询问的单个时点。未设置时，根据案例自身的时间折划分推导：训练窗口取最后一个验证窗口的尾段，服务日期取留出集内的首个交易日，模拟“模型已拟合到这里，今天在它之后”。采用推导而不是直接写死日期，是因为如果用不同的折数重建案例，每个折边界都会改变，手写日期却不会。也可以给任一参数赋日期字符串来手动锁定。
#
# `TRAINING_LOOKBACK_DAYS` 指定自动推导离线连接时间范围时，从 `TRAINING_END` 往回看多远。一个季度既有足够的行数展示连接行为，也不会多到难以阅读。
#
# `N_SAMPLE_ASSETS` 指定在线检索查询多少个品种。实盘系统会查询实际持仓的品种；这里用八只股票即可展示回答结构。
#
# `FEATURE_TTL_DAYS` 指定特征值在其时间戳之后还能用于服务多久。由于这里是日频特征，设为一个交易日：两个交易日前的值已过期，若仍拿它回答，就会用过去的数据冒充当前数据。
#
# `LIQUIDITY_WINDOW_DAYS` 与 `LIQUIDITY_RANK_DAYS` 根据训练窗口末段的平均成交金额决定抽选哪些股票。
#
# `SKEW_SEARCH_DAYS` 规定第 4 节刻意采用错误检索方式时，可以向未来查找下一个快照多远。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
TRAINING_START = None
TRAINING_END = None
AS_OF_DATE = None
TRAINING_LOOKBACK_DAYS = 91
N_SAMPLE_ASSETS = 8
FEATURE_TTL_DAYS = 1
LIQUIDITY_WINDOW_DAYS = 21
LIQUIDITY_RANK_DAYS = 30
SKEW_SEARCH_DAYS = 7

# %%
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import Markdown, display

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# 只按名称过滤指定警告。若笼统地忽略全部警告，读者需要看到的收敛与数值问题也会被掩盖。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
CODE_ROOT = CASE_DIR.parent.parent  # 仓库根目录（case_studies 位于仓库根目录）
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"

# 显示文字：用真实案例文件演示特征存储模式
print("Feature Store Patterns on Real Case-Study Artifacts")
print("=" * 60)

# %% [markdown]
# <a id="1-describe-the-feature-tables-the-way-a-store-would"></a>
#
# ## 1. 按特征存储的方式描述特征表
#
# **特征视图**是特征存储对一张特征表的描述，需要说明以下四个字段。
#
# **实体键**标出每行描述哪个对象，这里是 `symbol`；**事件时间戳**说明该行数值在何时成立，这里是 `timestamp`。这两列共同支持按历史时点正确连接：没有它们，系统即使找到一行，也不能判断当时是否已经可能知道其中的值。
#
# **有效期**规定某个值在其时间戳之后还能使用多久。它能让缺失数据显现出来，避免系统悄然返回过期答案。例如某只股票最新特征行是一周前的，若有效期（TTL）只有一个交易日，系统便会回答没有可用值；若不设有效期，就可能把上周的值当作今天的数据给出。
#
# **特征列**是视图实际提供的字段。这里有两张表：一张记录直接从价格计算的金融特征，另一张记录按折拟合的模型输出，包括 GARCH 拟合所得的条件波动率，以及经过分数阶差分的价格和成交量两条序列。


# %%
@dataclass
class FeatureViewSpec:
    name: str
    source_path: Path
    entity_key: str
    event_timestamp: str
    ttl_days: int
    feature_columns: list[str]


FINANCIAL_FEATURES = ["past_ret_21d", "vol_21d", "rsi_14", "sharpe_21d"]
MODEL_FEATURES = ["garch_cond_vol", "ffd_log_price", "ffd_log_volume"]

feature_views = [
    FeatureViewSpec(
        name="financial_features",
        source_path=CASE_DIR / "features" / "financial.parquet",
        entity_key="symbol",
        event_timestamp="timestamp",
        ttl_days=FEATURE_TTL_DAYS,
        feature_columns=FINANCIAL_FEATURES,
    ),
    FeatureViewSpec(
        name="model_based_features",
        source_path=CASE_DIR / "features" / "model_based.parquet",
        entity_key="symbol",
        event_timestamp="timestamp",
        ttl_days=FEATURE_TTL_DAYS,
        feature_columns=MODEL_FEATURES,
    ),
]

# %%
feature_registry = pd.DataFrame(
    [
        {
            "feature_view": spec.name,
            "source_path": spec.source_path.relative_to(CODE_ROOT),
            "entity_key": spec.entity_key,
            "event_timestamp": spec.event_timestamp,
            "ttl_days": spec.ttl_days,
            "n_features": len(spec.feature_columns),
        }
        for spec in feature_views
    ]
)
feature_registry

# %%
setup = yaml.safe_load(SETUP_PATH.read_text())
holdout_start = pd.Timestamp(setup["evaluation"]["holdout_start"])
holdout_end = pd.Timestamp(setup["evaluation"]["holdout_end"])
# 显示文字：留出期自 `{holdout_start.date()}` 开始
print(f"Holdout starts on {holdout_start.date()}")

# %%
timeline = pl.scan_parquet(feature_views[0].source_path).select("timestamp").unique().collect()
cv_splits = generate_cv_splits(timeline, case_study_id=CASE_STUDY_ID, label_buffer="1D")


# %% [markdown]
# <a id="which-sessions-a-feature-value-may-be-served-for"></a>
#
# ### 一个特征值可以对应哪些交易日提供服务？
#
# 特征值可以用于模型实际接受评估的交易日，因此特征存储的日期范围取滚动前推验证窗口与留出期的并集。
#
# 如果模型特征表中带有 `fold` 列，同一只股票在同一日期对于每个折各有一行，值来自该折自己的拟合结果，所以必须同时按时间窗口与折进行筛选。如果没有该列，一个股票日期只对应一行，单用日期区间就能选中。下方同时处理这两种结构，因为磁盘上两者都存在。


# %%
def folds_by_coverage(path, windows: list[tuple]) -> list[object]:
    # 中文说明
    # 按日期将每个评估窗口与数据文件中覆盖该窗口的折配对。
    #
    # 折 ID 是写入程序自行选择的标签，不是数据的固有属性。两种工具可能对完全相同的折采用相反的编号顺序。若直接用存储的 ID 与新生成的 ID 匹配，每个日期都可能连接到错误的拟合状态；由于两个 ID 都存在，连接甚至不会报错。应按两侧实际覆盖的日期排序配对，这种做法不依赖文件采用何种编号约定。
    """Pair each evaluation window with the artifact fold that covers it, by date.

    A fold id is a label the writer chose, not a property of the data, and two tools can
    number the same folds in opposite directions. Joining a stored id to a freshly
    generated one then pairs each date with the wrong fitted state and still succeeds,
    because both ids exist. Ordering both sides by the dates they cover is the pairing
    that holds whatever numbering wrote the file.
    """
    coverage = (
        pl.scan_parquet(path)
        .group_by("fold")
        .agg(pl.max("timestamp").alias("last_covered"))
        .collect()
        .sort("last_covered")
    )
    stored = coverage["fold"].to_list()
    if len(stored) != len(windows):
        raise ValueError(
            f"model_based.parquet carries {len(stored)} folds and this notebook derived "
            f"{len(windows)} evaluation windows. They cannot be paired by date, so the "
            "artifact does not describe the geometry this case study now declares; "
            "regenerate it against the current stage 04."
        )
    order = sorted(range(len(windows)), key=lambda i: windows[i])
    paired: list[object] = [None] * len(windows)
    for position, window_index in enumerate(order):
        paired[window_index] = stored[position]
    return paired


MODEL_BASED_PATH = feature_views[1].source_path
FOLD_KEYED_ARTIFACT = "fold" in pl.scan_parquet(MODEL_BASED_PATH).collect_schema().names()

validation_spans = [
    (pd.Timestamp(split["val_start"]).date(), pd.Timestamp(split["val_end"]).date())
    for split in cv_splits
]
model_windows = [*validation_spans, (holdout_start.date(), holdout_end.date())]
model_folds = (
    folds_by_coverage(MODEL_BASED_PATH, model_windows)
    if FOLD_KEYED_ARTIFACT
    else [None] * len(model_windows)
)
# 按日期匹配，而非按列表位置：列表哪一端是最新窗口取决于编号惯例，日期本身则不会改变。
last_validation_span = max(validation_spans)

training_end = TRAINING_END or str(last_validation_span[1])
training_start = TRAINING_START or str(
    max(
        last_validation_span[0],
        pd.Timestamp(training_end).date() - pd.Timedelta(days=TRAINING_LOOKBACK_DAYS),
    )
)
as_of_date = AS_OF_DATE or str(
    pl.scan_parquet(feature_views[0].source_path)
    .filter(pl.col("timestamp") >= holdout_start.date())
    .select(pl.min("timestamp"))
    .collect()
    .item()
)

assert pd.Timestamp(training_end) < holdout_start, (
    f"training window ends {training_end}, on or after the holdout opens "
    f"{holdout_start.date()}; the offline join would mix data the model may not see"
)
assert pd.Timestamp(training_start) <= pd.Timestamp(training_end), (
    f"training window runs {training_start} to {training_end}, which is backwards"
)
# 显示文字：离线训练窗口为 `{training_start}` 至 `{training_end}`；在线服务查询时点为 `{as_of_date}`
print(f"Offline training window {training_start} to {training_end}; serving as of {as_of_date}")

# %% [markdown]
# <a id="2-offline-training-retrieval-with-point-in-time-correctness"></a>
#
# ## 2. 保证时点正确的离线训练集检索
#
# 离线连接将决策日期可以观察到的特征值，与该日期之后形成的前瞻收益标签配对。特征存储必须遵守这项约定。这里特征在交易日 $t$ 收盘后可用，标签是下一交易日的收益，最早也要到下一根可以交易的 K 线才允许头寸发生变化。


# %%
def window_terms(clipped: list[tuple]) -> list[pl.Expr]:
    # 中文说明
    # 每个评估窗口生成一个谓词，最后通过 OR 合并成单一筛选条件。
    #
    # 若文件没有折列，一个窗口仅表示一段日期范围。若有折列，窗口还指定用哪一折拟合的状态评估该段日期，两者必须一起筛选：同一股票日期在不同折中各有一个值，若只按日期范围筛选，每折都会返回一行，却没有标准决定采用哪一行。
    """One predicate per evaluation window, to be OR-ed into a single filter.

    Where the artifact carries no fold column a window is a date range and nothing else.
    Where it does, the same window also names the fold whose fitted state that range is
    evaluated under, and the two are applied together: each fold holds its own value for
    the same stock-date, so a date range alone returns one row per fold with no rule for
    choosing between them.
    """
    if FOLD_KEYED_ARTIFACT:
        return [
            (pl.col("fold") == fold) & pl.col("timestamp").is_between(start, end)
            for fold, start, end in clipped
        ]
    return [pl.col("timestamp").is_between(start, end) for _, start, end in clipped]


# %%
def load_training_events(start: str, end: str) -> pl.DataFrame:
    labels = (
        pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
        .filter(
            (pl.col("timestamp") >= pl.lit(pd.Timestamp(start).date()))
            & (pl.col("timestamp") <= pl.lit(pd.Timestamp(end).date()))
        )
        .select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            "symbol",
            pl.col(PRIMARY_LABEL).alias("label"),
        )
        .collect()
    )
    return labels


# %%
def load_model_vintage(
    start: str | object,
    end: str | object,
    columns: list[str],
    assets: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载日期范围内每个决策日实际可供使用的模型特征。
    #
    # 对全部评估窗口的并集执行一次筛选，而不是对各窗口分别建表后拼接，因为拼接会悄然重复计算两个窗口共同覆盖的日期。单次筛选后，唯一可能留下的重复来自原数据文件本身；下方断言将拒绝这种情况。
    """Load the model features servable for each decision date in the range.

    One filter over the union of the evaluation windows rather than one frame per window
    concatenated: a concat would double-count any date two windows cover, and it would do
    it silently. Under a single filter the only duplication that can reach the result is
    the artifact's own, which the assertion below refuses.
    """
    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    clipped = [
        (fold, max(start_date, window_start), min(end_date, window_end))
        for fold, (window_start, window_end) in zip(model_folds, model_windows, strict=True)
        if window_start <= end_date and window_end >= start_date
    ]
    if not clipped:
        raise ValueError(
            f"No validation window and not the holdout covers {start}..{end}; "
            "the requested range lies outside every window this model was evaluated on"
        )
    frame = pl.scan_parquet(MODEL_BASED_PATH).filter(pl.any_horizontal(*window_terms(clipped)))
    if assets is not None:
        frame = frame.filter(pl.col("symbol").is_in(assets))
    result = frame.select(["symbol", "timestamp", *columns]).collect().sort(["timestamp", "symbol"])
    assert not result.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
        "a stock-date resolved to more than one model-based row; the evaluation windows "
        "this notebook derived are not disjoint over the requested range"
    )
    return result


# %% [markdown]
# <a id="the-two-assertions-above-are-the-governance-guard"></a>
#
# ### 上方两个断言构成治理约束
#
# 训练窗口必须按时间正向展开，且结束于留出期开始之前。断言放在推导之后，以便对手动固定日期的覆盖参数也生效；这正是它们存在的理由：自动推导的窗口不会越过留出期，手工输入的窗口却有可能。
#
# 这里应在有问题时拒绝建立训练集。否则故障不会显现：如果离线连接悄然纳入留出期之后的交易日，训练集看上去仍会很正常，但模型评估将失去意义。

# %% [markdown]
# <a id="point-in-time-join"></a>
#
# ### 按当时可得信息连接
#
# 每个训练事件是一个 (symbol, date) 组合和相应的标签。连接时使用恰好标有该日期的特征值，即该交易日收盘后已知的值；标签则是本次收盘到下次收盘的收益。任何特征缺失的行都被删除，不予填补，并打印剔除数，以免特征存储通过静默插补掩盖自身的覆盖缺口。


# %%
def offline_join(events: pl.DataFrame) -> pl.DataFrame:
    assert not events.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item()
    financial = (
        pl.scan_parquet(feature_views[0].source_path)
        .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
        .join(
            events.lazy().select(["symbol", "timestamp"]),
            on=["symbol", "timestamp"],
            how="inner",
        )
        .collect()
    )
    model_based = load_model_vintage(training_start, training_end, MODEL_FEATURES).join(
        events.select(["symbol", "timestamp"]), on=["symbol", "timestamp"], how="inner"
    )
    joined = (
        events.join(financial, on=["symbol", "timestamp"], how="left")
        .join(model_based, on=["symbol", "timestamp"], how="left")
        .sort(["timestamp", "symbol"])
    )
    assert joined.height == events.height
    assert not joined.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item()
    return joined.drop_nulls(FINANCIAL_FEATURES + MODEL_FEATURES)


training_events = load_training_events(training_start, training_end)
offline_training_set = offline_join(training_events)

# 显示文字：训练事件数：`{training_events.height:,}`
print(f"Training events:      {training_events.height:,}")
# 显示文字：离线连接后的行数：`{offline_training_set.height:,}`
print(f"Offline joined rows:  {offline_training_set.height:,}")
# 显示文字：因不完整而排除的行数：`{training_events.height - offline_training_set.height:,}`
print(f"Excluded incomplete:  {training_events.height - offline_training_set.height:,}")
offline_training_set.head(5)

# %% [markdown]
# <a id="3-retrieve-the-same-features-the-way-a-live-system-would"></a>
#
# ## 3. 像实盘系统一样检索同一组特征
#
# 上方离线连接已知需要哪些交易日，因此要求日期精确匹配。实盘系统手中只有一个时刻，需要找出各品种在该时刻或之前最新的可用值。这就是**截至指定时点（as-of）的检索**，在同一批表上执行的查询方式不同。
#
# 查询方式应该不同，但对于同一时点必须得到同一答案。如果在离线连接覆盖的日期进行截至该时点的检索，应恰好返回离线连接使用的值；否则模型上线时收到的输入就偏离训练时的数据。第 4 节实际度量规则错开一个交易日会造成什么差异。


# %%
def sample_assets(n_assets: int) -> list[str]:
    from data import load_us_equities

    rank_from = pd.Timestamp(training_end).date() - pd.Timedelta(days=LIQUIDITY_RANK_DAYS)
    prices = load_us_equities(start_date=training_start, end_date=training_end)
    universe = (
        prices.lazy()
        .sort("symbol", "timestamp")
        .with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))
        .with_columns(
            pl.col("dollar_volume")
            .rolling_mean(LIQUIDITY_WINDOW_DAYS)
            .over("symbol")
            .alias("avg_dollar_volume")
        )
        .filter(
            (pl.col("timestamp") >= rank_from)
            & (pl.col("timestamp") <= pd.Timestamp(training_end).date())
        )
        .group_by("symbol")
        .agg(pl.col("avg_dollar_volume").mean().alias("mean_dollar_volume"))
        .sort("mean_dollar_volume", descending=True)
        .head(n_assets)
        .collect()
    )
    return universe.get_column("symbol").to_list()


# %% [markdown]
# <a id="latest-known-snapshot"></a>
#
# ### 最后已知的快照
#
# 先选截止时刻或更早的记录，排序后每个品种取最后一行。关键就是 `<=`：若用 `<`，会漏掉当日自身的值；而用 `>` 的情形就是第 4 节的反例。


# %%
def latest_snapshot(
    source_path: Path, as_of_date: str, assets: list[str], columns: list[str]
) -> pl.DataFrame:
    cutoff = pd.Timestamp(as_of_date).date()
    return (
        pl.scan_parquet(source_path)
        .filter((pl.col("timestamp") <= pl.lit(cutoff)) & pl.col("symbol").is_in(assets))
        .select(["symbol", "timestamp", *columns])
        .sort(["symbol", "timestamp"])
        .group_by("symbol")
        .tail(1)
        .collect()
    )


# %%
def latest_model_snapshot(as_of_date: str, assets: list[str]) -> pl.DataFrame:
    start = holdout_start if pd.Timestamp(as_of_date) >= holdout_start else pd.Timestamp(as_of_date)
    panel = load_model_vintage(start, as_of_date, MODEL_FEATURES, assets)
    return panel.group_by("symbol").tail(1).sort("symbol")


sampled_assets = sample_assets(N_SAMPLE_ASSETS)
online_financial = latest_snapshot(
    feature_views[0].source_path, as_of_date, sampled_assets, FINANCIAL_FEATURES
)
online_model = latest_model_snapshot(as_of_date, sampled_assets)
online_snapshot = online_financial.join(online_model, on=["symbol", "timestamp"], how="inner").sort(
    "symbol"
)

# %% [markdown]
# <a id="online-snapshot"></a>
#
# ### 在线快照

# %%
online_snapshot

# %% [markdown]
# <a id="4-measure-what-one-session-of-look-ahead-costs"></a>
#
# ## 4. 度量偷看未来一个交易日的代价
#
# 要测量的故障只差一个比较运算符。上面的 `latest_snapshot` 取截止时点或之前的最后一行；下方的 `leaked_snapshot` 则取截止时点之后的第一行。在代码中只是 `<=` 与 `>` 的差别。对应到生产环境，就是服务路径读取表中最新的一行，却不验证决策时是否已能知道它；例如批处理今晚提前写入明日特征，而服务查询没有筛选日期。
#
# 提前读取一个交易日是这种错误最小的形式。下方将比较它对整个特征向量的影响。


# %%
def leaked_snapshot(as_of_date: str, assets: list[str]) -> pl.DataFrame:
    cutoff = pd.Timestamp(as_of_date).date()
    future_end = min(
        (pd.Timestamp(cutoff) + pd.Timedelta(days=SKEW_SEARCH_DAYS)).date(), holdout_end.date()
    )
    financial = (
        pl.scan_parquet(feature_views[0].source_path)
        .filter((pl.col("timestamp") > pl.lit(cutoff)) & pl.col("symbol").is_in(assets))
        .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
        .sort(["symbol", "timestamp"])
        .group_by("symbol")
        .head(1)
    )
    model_based = (
        load_model_vintage(cutoff, future_end, MODEL_FEATURES, assets)
        .lazy()
        .filter(pl.col("timestamp") > pl.lit(cutoff))
        .sort(["symbol", "timestamp"])
        .group_by("symbol")
        .head(1)
    )
    return (
        financial.join(model_based, on=["symbol", "timestamp"], how="inner")
        .collect()
        .sort("symbol")
    )


future_snapshot = leaked_snapshot(as_of_date, sampled_assets)
comparison = (
    online_snapshot.rename({col: f"{col}_correct" for col in FINANCIAL_FEATURES + MODEL_FEATURES})
    .join(
        future_snapshot.rename(
            {col: f"{col}_leaked" for col in FINANCIAL_FEATURES + MODEL_FEATURES}
        ),
        on="symbol",
        how="inner",
    )
    .to_pandas()
)

# %%
skew_rows = []
for column in FINANCIAL_FEATURES + MODEL_FEATURES:
    skew_rows.append(
        {
            "feature": column,
            "mean_abs_delta": np.abs(
                comparison[f"{column}_leaked"] - comparison[f"{column}_correct"]
            ).mean(),
            "max_abs_delta": np.abs(
                comparison[f"{column}_leaked"] - comparison[f"{column}_correct"]
            ).max(),
        }
    )
skew_table = pd.DataFrame(skew_rows).sort_values("mean_abs_delta", ascending=False)
skew_table

# %%
largest_skew = skew_table.iloc[0]
# 显示文字：使用下一交易日的数据提供特征服务，会使每项特征都发生变化。其中 ``{largest_skew['feature']}`` 的变化最大，在样本股票上的平均绝对变化量为 `{largest_skew['mean_abs_delta']:.4g}`。给定幅度的变化是否重要，取决于模型。这里要注意的是，只要有一项特征发生变化，用第一组向量训练的模型在线上收到的就已经是另一组向量。
display(
    Markdown(
        f"Serving one session late moves every feature. `{largest_skew['feature']}` moves "
        f"most, by {largest_skew['mean_abs_delta']:.4g} on average across the sampled names. "
        "Whether a given size matters depends on the model; that any of them move is the "
        "point, because a model trained on the first vector is being served the second."
    )
)

# %% [markdown]
# <a id="5-record-where-each-view-came-from"></a>
#
# ## 5. 记录每个视图从哪里来
#
# 只列出特征名称的登记表能告诉你有哪些特征。操作人员发现某个输出值有问题时，更需要知道它来自哪个文件、包含多少行、覆盖哪些日期，以及有多少个不同的“实体—时间戳”键。如果行数大于键数，表明同一个键对应多个值，系统的答案就取决于它恰好选中了哪一行。

# %%
lineage_rows = []
for spec in feature_views:
    stats = (
        pl.scan_parquet(spec.source_path)
        .select(
            pl.len().alias("rows"),
            pl.min("timestamp").alias("min_date"),
            pl.max("timestamp").alias("max_date"),
            pl.struct("symbol", "timestamp").n_unique().alias("unique_keys"),
        )
        .collect()
        .row(0)
    )
    lineage_rows.append(
        {
            "feature_view": spec.name,
            "rows": stats[0],
            "start": pd.Timestamp(stats[1]).date(),
            "end": pd.Timestamp(stats[2]).date(),
            "unique_keys": stats[3],
            "features": ", ".join(spec.feature_columns),
        }
    )
lineage_table = pd.DataFrame(lineage_rows)
lineage_table

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ordered = skew_table.iloc[::-1]
ax.barh(ordered["feature"], ordered["mean_abs_delta"], color=COLORS["negative"])
# 显示文字：特征读取错位一个交易日后的变化
# 显示文字：截至 `{as_of_date}`，`{N_SAMPLE_ASSETS}` 只样本股票的平均绝对差值
add_message_title(
    ax,
    "Feature change under a one-session serving error",
    subtitle=f"Mean absolute difference across {N_SAMPLE_ASSETS} names, as of {as_of_date}",
)
# 显示文字：特征值的绝对差值
ax.set_xlabel("Absolute difference in feature value")
# 显示文字：水平条形图中每项特征对应一根条形，差异最大的排在首位。条长表示：用正确的截至指定时点检索返回的特征值，与误读下一交易日所得值之间的平均绝对差。
show_with_alt(
    fig,
    "Horizontal bar chart, one bar per feature, sorted with the largest at the top. Each "
    "bar is the mean absolute difference between the feature value a correct as-of "
    "retrieval returns and the value the next-session retrieval returns.",
)

# %% [markdown]
# 由于各项特征量纲不同，条形的尺度也不同。例如相对强弱指标的范围是 0 至 100，而年化波动率通常是一个较小的小数。因此图中按变化的原始数值幅度排序，不表示各特征影响可以直接比较。贴近轴线的条形也并非零，上方表中给出了实际大小。一个比较运算符写错，就会改变整个向量，不只影响其中一个特征。

# %% [markdown]
# 特征存储的约定可以归纳为三句话：离线连接取各决策时点已知的特征值；在线检索按同一时点规则，取决策时刻已知的最后一个值；登记表说明两者来自哪里。Feast 能自动完成这三项工作，`05b_feast_live` 会展示具体方法。了解这些规则很重要，因为若时间戳列配错，系统就会把错误的规则也自动化。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 一张特征表需要实体键、事件时间戳和有效期，才能正确提供特征服务。前两项支持时点连接，第三项则让缺失行报告为无可用数据，避免以过期值替代。
# 2. 训练与在线服务向同一份数据提出不同查询：前者精确匹配日期，后者查找该时点或更早的最新值。两种方式在共同覆盖的时点应一致，不一致就会出现训练与服务偏差。
# 3. 对偏差应实际测量。提前读取一个交易日只是最小的错误，就已经改变所有特征；如果提前得更多，代码表面上也不会出现明显不同。
# 4. 在构建训练集的地方检查留出边界，越界时拒绝构建。若连接悄悄纳入模型不应看到的交易日，将得到一份看起来正常的训练集和一个没有意义的评估。
# 5. 为各个视图记录数据来源沿革，包括不同“实体—时间戳”键的数量。如果行数多于键数，每键便有多个值，系统返回的结果就取决于碰巧选了哪个。
#
# **已知局限**
#
# - 本例度量的是特征向量上的偏差，没有测量模型使用这些向量后产生的影响。某个几乎不用的特征即使变化很大，也可能不如模型高度依赖的某个特征略微变化重要，这里没有按模型依赖程度加权。
# - 在某天检验八只股票足以说明错误影响了每项特征，却不能估计其他日期的误差幅度。
# - 本例声明了有效期，但没有执行 TTL 检查：检索只按日期筛选，没有按 TTL 判断是否过期。真实的特征存储应拒绝过期读取。
# - 这里的离线存储是直接读取的两份 Parquet 文件。生产特征存储还会有用于在线服务的键值层，两层一致性本身是另一个问题，本例没有讨论。
#
# **下一步**：参阅 `05b_feast_live` 了解如何用 Feast 自动化相同流程，或参阅 `06_mlflow_experiments` 了解实验跟踪。
