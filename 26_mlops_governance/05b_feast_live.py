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
# <a id="feature-store-with-feast-live-integration"></a>
#
# # 使用 Feast 特征存储：实际集成
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **对应书中内容**：第 26 章第 26.6 节。
# **配套笔记本**：[`05_feast_feature_store`](05_feast_feature_store.ipynb)，其中使用 Polars 实现相同工作。
#
# **学习目标**：
# - 从磁盘上已有的 Parquet 文件建立本地 Feast 仓库，用代码声明实体、数据源与特征视图。
# - 为 Feast 提供需要查询的“实体—时间戳”组合来构建训练集，并像实盘系统一样查询单个时刻。
# - 将 Feast 的回答与 `05` 手写连接的结果逐特征核对，若不同则检查配置是否有误，而不是将其草率归因于舍入。
#
# `05` 用手写代码实现离线连接、按时点检索以及偏差度量，便于看清每条规则。本笔记本将同一工作交给开源特征存储系统 **Feast**，再核对两边是否一致。
#
# 重点在核对。特征存储的行为由配置决定：时间戳字段、实体键、有效期都是声明。配错一个，存储仍可能正常运行并回答每条查询，却每次都选错数据。将它与能逐条读懂规则的实现比较，才能发现这类问题。
#
# **预备条件**：需要 `pip install 'feast>=0.40'`（包含在 `[mlops]` 可选依赖组中）。

# %%
# 中文说明
# 使用 Feast 的特征存储：执行与笔记本 05 相同的检索，并与其结果核对。
"""Feature Store with Feast: the same retrievals as notebook 05, checked against it."""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `TRAINING_START`、`TRAINING_END` 和 `AS_OF_DATE` 界定两次检索的范围。若未设置，就像 `05` 中一样，根据案例研究的折划分推导这些日期。原因也相同：在这里写死一个日期，就等于断言某个折的边界落在那一天。重建案例会移动各个边界，写死的日期却不会随之移动。
#
# `FEATURE_TTL_DAYS` 是两个 Feast 视图声明的有效期。对于日频特征表，两天的有效期意味着上一交易日的值仍可用于服务。若查询日期没有对应的行，Feast 就会沿用前一行的值。这正是特征存储的功能，也使下文的一致性检验多了一个条件。手写连接要求键精确匹配，在这样的日期不会返回结果，因此只有将事件集限制为两个数据源实际都包含的键，两条检索路径才会得到一致的结果。
#
# `SOURCE_PAD_DAYS` 将交给 Feast 的 Parquet 副本向训练窗口两侧扩展，使有效期内的回溯和截至指定时点的查询都有可检索的记录。
#
# `PARITY_TOLERANCE` 规定两个实现对每项特征所允许的差值。原文称，容差设得远低于正确连接可能产生的任何差值。检验要发现的是选错行的情况：若特征存储选错了日期，两者就会相差该特征当天的变动量，比这项容差大许多个数量级。〔译注：原文此处写的是“正确连接”。若两个实现选中同一行且数值完全一致，差值就是零。按本段区分舍入误差与错行误差的用意，容差应能容纳可接受的舍入误差，同时远小于错行造成的差值。〕
#
# `N_SAMPLE_ASSETS`、`LIQUIDITY_WINDOW_DAYS` 和 `LIQUIDITY_RANK_DAYS` 根据训练窗口末段的平均成交金额，选出截至指定时点的检索所查询的股票。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
TRAINING_START = None
TRAINING_END = None
AS_OF_DATE = None
TRAINING_LOOKBACK_DAYS = 91
N_SAMPLE_ASSETS = 8
FEATURE_TTL_DAYS = 2
SOURCE_PAD_DAYS = 30
LIQUIDITY_WINDOW_DAYS = 21
LIQUIDITY_RANK_DAYS = 30
PARITY_TOLERANCE = 1e-10

# %%
import shutil
import tempfile
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir

# 只按名称过滤指定警告。若笼统地忽略全部警告，读者需要看到的收敛与数值问题也会被掩盖。
warnings.filterwarnings("ignore", category=FutureWarning, module="feast")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)

FINANCIAL_FEATURES = ["past_ret_21d", "vol_21d", "rsi_14", "sharpe_21d"]
MODEL_FEATURES = ["garch_cond_vol", "ffd_log_price", "ffd_log_volume"]
ALL_FEATURES = FINANCIAL_FEATURES + MODEL_FEATURES

# 显示文字：使用 Feast 特征存储：实际集成
print("Feature Store with Feast: Live Integration")
print("=" * 60)


# %% [markdown]
# <a id="1-import-feast"></a>
#
# ## 1. 导入 Feast
#
# 四个类分别承载不同的声明。`Entity` 指明每行描述什么实体，以及哪一列标识它。`FileSource` 指向一张表，并指定哪一列是事件时间戳。`FeatureView` 把数据源、带类型的特征清单以及有效期绑定起来。`FeatureStore` 则是注册这些声明的仓库，也是所有查询都要经过的对象。

# %%
from feast import Entity, FeatureStore, FeatureView, Field, FileSource
from feast.data_format import ParquetFormat
from feast.types import Float64
from feast.value_type import ValueType

# 显示文字：已成功导入 Feast
print("Feast imported successfully")


# %% [markdown]
# <a id="2-prepare-feast-compatible-source-files"></a>
#
# ## 2. 准备与 Feast 兼容的数据源文件
#
# Feast 离线存储以日期时间类型的时间戳完成时点连接，而这些 Parquet 文件使用 `Date`。这里仅针对两侧留有缓冲的窗口写入临时副本，并在副本中转换列类型，不会写入案例自身的文件。生产环境通常会在物化数据源的任务中完成一次转换，不必伴随每次查询重复进行。

# %%
feast_tmp = tempfile.mkdtemp(prefix="feast_ml4t_")
feast_data_dir = Path(feast_tmp) / "data"
feast_data_dir.mkdir()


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


financial_src = CASE_DIR / "features" / "financial.parquet"
model_src = CASE_DIR / "features" / "model_based.parquet"

financial_feast_path = feast_data_dir / "financial.parquet"
model_feast_path = feast_data_dir / "model_based.parquet"

setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
holdout_start = pd.Timestamp(setup["evaluation"]["holdout_start"])
holdout_end = pd.Timestamp(setup["evaluation"]["holdout_end"])
timeline = pl.scan_parquet(financial_src).select("timestamp").unique().collect()
cv_splits = generate_cv_splits(timeline, case_study_id=CASE_STUDY_ID, label_buffer="1D")
# 特征值可为模型实际接受评估的交易日提供服务，因此交给 Feast 的日期范围取验证窗口与留出期的并集。
validation_spans = [
    (pd.Timestamp(split["val_start"]).date(), pd.Timestamp(split["val_end"]).date())
    for split in cv_splits
]
model_windows = [*validation_spans, (holdout_start.date(), holdout_end.date())]
# 表中若有折列，同一股票日期在每折中各出现一次，必须同时应用窗口与折条件；若没有折列，只按日期范围即可选出。
FOLD_KEYED_ARTIFACT = "fold" in pl.scan_parquet(model_src).collect_schema().names()
model_folds = (
    folds_by_coverage(model_src, model_windows)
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
    pl.scan_parquet(financial_src)
    .filter(pl.col("timestamp") >= holdout_start.date())
    .select(pl.min("timestamp"))
    .collect()
    .item()
)
assert pd.Timestamp(training_end) < holdout_start, (
    f"training window ends {training_end}, on or after the holdout opens "
    f"{holdout_start.date()}; the offline join would mix data the model may not see"
)
# 显示文字：离线训练窗口为 `{training_start}` 至 `{training_end}`；在线服务查询时点为 `{as_of_date}`
print(f"Offline training window {training_start} to {training_end}; serving as of {as_of_date}")

train_start = pd.Timestamp(training_start).date()
train_end = pd.Timestamp(training_end).date()
# 在两侧扩展范围，以便回看与按时点查询都能找到所需记录。
filter_start = train_start - timedelta(days=SOURCE_PAD_DAYS)
filter_end = train_end + timedelta(days=SOURCE_PAD_DAYS)

(
    pl.scan_parquet(financial_src)
    .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
    .filter((pl.col("timestamp") >= filter_start) & (pl.col("timestamp") <= filter_end))
    .with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    .collect()
    .write_parquet(financial_feast_path)
)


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


# %% [markdown]
# 对所有评估窗口的并集应用单一筛选条件，构建模型特征副本。如果逐窗口建表再拼接，就会在不报错的情况下重复计算两个窗口共同覆盖的日期。

# %%
_span_lo = pd.Timestamp(filter_start).date()
_span_hi = pd.Timestamp(filter_end).date()
model_spans = [
    (fold, max(_span_lo, start), min(_span_hi, end))
    for fold, (start, end) in zip(model_folds, model_windows, strict=True)
    if start <= _span_hi and end >= _span_lo
]
if not model_spans:
    raise ValueError(
        f"No validation window and not the holdout covers {_span_lo}..{_span_hi}; "
        "the materialization range lies outside every window this model was evaluated on"
    )
model_features = (
    pl.scan_parquet(model_src)
    .filter(pl.any_horizontal(*window_terms(model_spans)))
    .select(["symbol", "timestamp", *MODEL_FEATURES])
    .collect()
    .sort(["timestamp", "symbol"])
)
assert not model_features.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
    "a stock-date resolved to more than one model-based row; the evaluation windows "
    "this notebook derived are not disjoint over the materialization range"
)
model_features.with_columns(pl.col("timestamp").cast(pl.Datetime("ns"))).write_parquet(
    model_feast_path
)

fin_rows = pl.scan_parquet(financial_feast_path).select(pl.len()).collect().item()
mod_rows = pl.scan_parquet(model_feast_path).select(pl.len()).collect().item()
# 显示文字：金融特征：`{fin_rows:,}` 行 → `{financial_feast_path.name}`
print(f"Financial features: {fin_rows:,} rows → {financial_feast_path.name}")
# 显示文字：模型特征：`{mod_rows:,}` 行 → `{model_feast_path.name}`
print(f"Model-based features: {mod_rows:,} rows → {model_feast_path.name}")


# %% [markdown]
# <a id="3-create-the-feast-repository"></a>
#
# ## 3. 创建 Feast 仓库
#
# Feast 仓库需要一个 `feature_store.yaml` 来声明项目名称、提供方、登记表位置及存储后端。这里使用本地文件提供方，登记表和在线存储都用 SQLite。

# %%
feast_config = {
    "project": "ml4t_feature_store",
    "provider": "local",
    "registry": {"path": str(Path(feast_tmp) / "registry.db")},
    "online_store": {"type": "sqlite", "path": str(Path(feast_tmp) / "online.db")},
    "offline_store": {"type": "file"},
    "entity_key_serialization_version": 3,
}
config_path = Path(feast_tmp) / "feature_store.yaml"
config_path.write_text(yaml.dump(feast_config))
# 显示文字：Feast 仓库：`{feast_tmp}`
print(f"Feast repo: {feast_tmp}")
print(yaml.dump(feast_config, default_flow_style=False))


# %% [markdown]
# <a id="4-define-entity-and-feature-views"></a>
#
# ## 4. 定义实体与特征视图
#
# 实体使用 `symbol`，它是本仓库各案例文件共同采用的标识符。每个视图映射到一个 Parquet 数据源，并声明特征及其类型，因为 Feast 会在注册时验证结构，不等到查询时才检查。
#
# 有效期限定查询可以向前追溯多久。当设为 `FEATURE_TTL_DAYS` 时，若请求日期没有自己的记录，系统会返回有效天数内最近的一行；若已有记录距请求时点过久，则返回无数据，以免给出过期值。设置太短，合理的查询也会返回空值；设置太长，又可能用已不能描述所问时刻的数据作答。

# %%
symbol_entity = Entity(
    name="symbol",
    join_keys=["symbol"],
    value_type=ValueType.STRING,
    description="Stock ticker symbol",
)

financial_source = FileSource(
    path=str(financial_feast_path.resolve()),
    timestamp_field="timestamp",
    file_format=ParquetFormat(),
)

model_source = FileSource(
    path=str(model_feast_path.resolve()),
    timestamp_field="timestamp",
    file_format=ParquetFormat(),
)

financial_fv = FeatureView(
    name="financial_features",
    entities=[symbol_entity],
    schema=[Field(name=col, dtype=Float64) for col in FINANCIAL_FEATURES],
    source=financial_source,
    ttl=timedelta(days=FEATURE_TTL_DAYS),
)

model_fv = FeatureView(
    name="model_features",
    entities=[symbol_entity],
    schema=[Field(name=col, dtype=Float64) for col in MODEL_FEATURES],
    source=model_source,
    ttl=timedelta(days=FEATURE_TTL_DAYS),
)

print("Defined:")
print(f"  Entity:  {symbol_entity.name} (join_key={symbol_entity.join_key})")
# 显示文字：视图 1：`{financial_fv.name}`（`{len(FINANCIAL_FEATURES)}` 项特征）
print(f"  View 1:  {financial_fv.name} ({len(FINANCIAL_FEATURES)} features)")
# 显示文字：视图 2：`{model_fv.name}`（`{len(MODEL_FEATURES)}` 项特征）
print(f"  View 2:  {model_fv.name} ({len(MODEL_FEATURES)} features)")


# %% [markdown]
# <a id="5-apply-the-feature-store"></a>
#
# ## 5. 应用特征存储配置
#
# `store.apply()` 将实体与特征视图注册到 Feast 登记表中。调用后，特征存储就知道去哪里找每项特征、使用哪个实体键连接，以及依据哪个时间戳字段保证数据在历史时点上正确。

# %%
store = FeatureStore(repo_path=feast_tmp)
store.apply([symbol_entity, financial_fv, model_fv])

registered_views = store.list_feature_views()
registered_entities = store.list_entities()
# 显示文字：已注册 `{len(registered_entities)}` 个实体、`{len(registered_views)}` 个特征视图
print(f"Registered {len(registered_entities)} entities, {len(registered_views)} feature views")
for fv in registered_views:
    print(f"  {fv.name}: {[f.name for f in fv.features]}")


# %% [markdown]
# <a id="6-offline-retrieval-the-point-in-time-join"></a>
#
# ## 6. 离线检索：按时点连接
#
# 这是 Feast 的核心查询。它接收由 `(symbol, event_timestamp)` 配对组成的表，即训练集需要取得特征的各个时点；对每一对，在有效期限内返回该时刻或更早的最新特征。这里的特征在当日收盘后已知，标签是下一交易日收益，仓位最早于下一交易日生效，因此二者配对构成次一根 K 线上的决策。
#
# <a id="restricting-the-event-set-and-why-the-parity-check-needs-it"></a>
#
# ### 限制事件集，以及为什么一致性核对需要这么做
#
# 对于本身没有特征行的日期，两种实现采用不同语义。Feast 会在有效期内沿用上一条记录；`05` 的精确键连接则无结果。二者都符合各自的约定，若在这样的日期比较，不一致只是查询语义所致，无法证明哪种实现有错。
#
# 当训练窗口跨过相邻验证窗口之间的隔离期，或延伸到最后一个验证窗口之后，就会出现这种日期。具体窗口内是否存在，取决于时间折的边界结构。下方打印的计数分别说明哪些事件被丢弃，以及缺哪一类来源：缺少模型特征的键，正是这里限制事件集所针对的情况；缺少金融特征则是另一种问题，不能在一个总数中混为一谈。

# %%
requested = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
    .filter(
        (pl.col("timestamp") >= pl.lit(pd.Timestamp(training_start).date()))
        & (pl.col("timestamp") <= pl.lit(pd.Timestamp(training_end).date()))
    )
    .select("symbol", "timestamp", pl.col(PRIMARY_LABEL).alias("label"))
    .collect()
)
financial_keys = (
    pl.scan_parquet(financial_feast_path)
    .select(pl.col("symbol"), pl.col("timestamp").cast(pl.Date))
    .unique()
    .collect()
)
labels = requested.join(
    model_features.select("symbol", "timestamp"), on=["symbol", "timestamp"]
).join(financial_keys, on=["symbol", "timestamp"])
if labels.is_empty():
    raise ValueError(
        f"No event in {training_start}..{training_end} has a row in both feature sources. "
        "Both join paths would return nothing, and the parity check below reads an "
        "empty difference as a match, so it would report every feature matching."
    )
if labels.height < requested.height:
    dropped = requested.join(
        labels.select("symbol", "timestamp"), on=["symbol", "timestamp"], how="anti"
    )
    no_model = dropped.join(
        model_features.select("symbol", "timestamp"), on=["symbol", "timestamp"], how="anti"
    ).height
    no_financial = dropped.join(financial_keys, on=["symbol", "timestamp"], how="anti").height
    # 若某事件在两个来源中均缺失，它会同时计入这两个数量。
    both = no_model + no_financial - dropped.height
    # 显示文字：`{requested.height:,}` 个事件中剔除 `{dropped.height:,}` 个：`{no_model:,}` 个缺少对应拟合版本的模型特征，`{no_financial:,}` 个没有金融特征行，`{both:,}` 个两者皆缺。
    print(
        f"Dropped {dropped.height:,} of {requested.height:,} events: "
        f"{no_model:,} with no fitted model-feature vintage, "
        f"{no_financial:,} with no financial-feature row, "
        f"{both:,} missing from both."
    )

entity_df = labels.select(
    "symbol",
    pl.col("timestamp").cast(pl.Datetime("ns")).alias("event_timestamp"),
).to_pandas()

# 显示文字：实体 DataFrame：`{len(entity_df):,}` 行
print(f"Entity DataFrame: {len(entity_df):,} rows")
# 显示文字：日期范围：`{entity_df['event_timestamp'].min()}` → `{entity_df['event_timestamp'].max()}`
print(f"Date range: {entity_df['event_timestamp'].min()} → {entity_df['event_timestamp'].max()}")
print(f"Symbols: {entity_df['symbol'].nunique()}")


# %%
feature_refs = [f"financial_features:{col}" for col in FINANCIAL_FEATURES] + [
    f"model_features:{col}" for col in MODEL_FEATURES
]

feast_training = store.get_historical_features(
    entity_df=entity_df,
    features=feature_refs,
).to_df()

feast_training = feast_training.dropna(subset=ALL_FEATURES)
feast_training = feast_training.sort_values(["event_timestamp", "symbol"]).reset_index(drop=True)

# 显示文字：Feast 离线连接：`{len(feast_training):,}` 行 × `{len(feast_training.columns)}` 列
print(f"Feast offline join: {len(feast_training):,} rows × {len(feast_training.columns)} columns")
feast_training.head()


# %% [markdown]
# <a id="7-check-feast-against-the-hand-written-join"></a>
#
# ## 7. 将 Feast 的结果与手写连接核对
#
# 对同一组事件执行两次查询，分别使用 Feast 的时点连接和 `05` 构建的精确键连接。两者应返回相同的行，每行的值也应一致。
#
# 这里若出现不一致，说明配置有误，而非数值计算出了问题。两条路径读取相同的 Parquet 文件，因此，结果有差异就意味着它们选取了不同的行。可能的原因包括时间戳字段指定错误、实体键无法唯一标识一行，或依据折 ID 而非日期选择了拟合版本。每一种错误都会让特征存储照常运行，却给出错误结果。因此需要逐项比较特征，并将容差设得远低于正确连接可能产生的任何差异〔译注：按上文，正确连接应返回完全相同的值，差异为零，因此这里关于容差的表述按字面无法成立。〕
#
# 这项检查无法发现有效期设得过长的问题。参与比较的每个事件在当天都有特征行，两条路径都会取当天的行，无须回看。即使有效期设为一年，也不会改变任何值。要发现这种配置错误，需要选取当天没有特征行的事件，使最近一行距事件时点的时长分别落在所声明期限的两侧。这需要另一项测试。


# %%
def polars_offline_join() -> pl.DataFrame:
    # 中文说明
    # 重现笔记本 05 的手写离线连接。
    """Reproduce the manual offline join from notebook 05."""
    events = labels.select("symbol", "timestamp")

    financial = (
        pl.scan_parquet(financial_feast_path)
        .with_columns(pl.col("timestamp").cast(pl.Date))
        .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
        .join(events.lazy(), on=["symbol", "timestamp"], how="inner")
    )
    model_based = (
        pl.scan_parquet(model_feast_path)
        .with_columns(pl.col("timestamp").cast(pl.Date))
        .select(["symbol", "timestamp", *MODEL_FEATURES])
        .join(events.lazy(), on=["symbol", "timestamp"], how="inner")
    )
    return (
        financial.join(model_based, on=["symbol", "timestamp"], how="inner")
        .drop_nulls(ALL_FEATURES)
        .collect()
        .sort(["timestamp", "symbol"])
    )


polars_result = polars_offline_join()
# 显示文字：Polars 离线连接：`{polars_result.height:,}` 行
print(f"Polars offline join: {polars_result.height:,} rows")
# 显示文字：Feast 离线连接：`{len(feast_training):,}` 行
print(f"Feast offline join:  {len(feast_training):,} rows")
# 显示文字：行数是否一致：`{polars_result.height == len(feast_training)}`
print(f"Row count match:     {polars_result.height == len(feast_training)}")


# %%
# 比较每个事件对应一行的完整结果。
polars_pd = polars_result.to_pandas().rename(columns={"timestamp": "event_timestamp"})
# 将连接键的时间戳类型与时区对齐至 Feast 使用的 ns + UTC。
polars_pd["event_timestamp"] = pd.to_datetime(polars_pd["event_timestamp"], utc=True)
feast_training["event_timestamp"] = pd.to_datetime(feast_training["event_timestamp"], utc=True)

merged = polars_pd.merge(
    feast_training,
    on=["symbol", "event_timestamp"],
    how="inner",
    suffixes=("_polars", "_feast"),
)
assert len(merged) > 0, "Nothing to compare - a parity check over zero rows proves nothing."
assert len(polars_pd) == len(feast_training) == len(merged)

mismatches = []
for col in ALL_FEATURES:
    diff = (merged[f"{col}_polars"] - merged[f"{col}_feast"]).abs()
    max_diff = float(diff.max()) if len(diff) else 0.0
    mismatches.append(
        {"feature": col, "max_abs_diff": max_diff, "match": max_diff < PARITY_TOLERANCE}
    )

match_df = pd.DataFrame(mismatches)
match_df

# %%
n_match = int(match_df["match"].sum())
n_total = len(match_df)
mismatch_cols = match_df.loc[~match_df["match"], "feature"].tolist()
# 显示文字：一致性：`{n_match}`/`{n_total}` 项特征在 `{PARITY_TOLERANCE:g}` 的容差内相符。
print(f"Parity: {n_match}/{n_total} features match within {PARITY_TOLERANCE:g}.")
if mismatch_cols:
    # 显示文字：存在差异的列：`{mismatch_cols}`
    print(f"Differing columns: {mismatch_cols}")
assert n_match == n_total, f"Feast parity failed for {mismatch_cols}"


# %% [markdown]
# 上面的断言使这一步成为真正的检查：只要任一特征不同，笔记本就停止。能够看到后续单元，便意味着两边已经相符。
#
# 这种一致的含义比表面看起来要窄。数据源按每个滚动前推折保存一个拟合模型的特征版本；两条路径都在比较前选择在各决策日期有效的版本。这一步必须在两边都做对，否则同一股票日期将对应多行，连接会成倍扩张，或者选到根据未来数据拟合的版本。一致只能说明两个实现选中了同一个版本；选择是否正确，还要依靠上方按日期将窗口与折配对的依据。


# %% [markdown]
# <a id="8-online-style-as-of-retrieval"></a>
#
# ## 8. 模拟在线服务的按时点检索
#
# 实际系统调用 `get_online_features`，从物化任务持续更新的键值存储中读取。搭建这样的系统需要本例未提供的基础设施，因此这里使用 `get_historical_features`，并为每个实体提供一个时间戳，以相同的请求结构从离线存储取得回答。
#
# 重点是请求形状：查询少量品种，在同一时刻每个品种返回一行，这正是模型服务每次决策所发出的请求。本例没有复现在线延迟，也未检验在线存储中的值是否等于离线存储在同一时点本应返回的值。


# %%
def sample_assets(n_assets: int) -> list[str]:
    from data import load_us_equities

    rank_from = pd.Timestamp(training_end).date() - pd.Timedelta(days=LIQUIDITY_RANK_DAYS)
    prices = load_us_equities(start_date=training_start, end_date=training_end)
    return (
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
        .get_column("symbol")
        .to_list()
    )


sampled = sample_assets(N_SAMPLE_ASSETS)
as_of_entity_df = pd.DataFrame(
    {
        "symbol": sampled,
        "event_timestamp": pd.Timestamp(as_of_date),
    }
)

online_style = store.get_historical_features(
    entity_df=as_of_entity_df,
    features=feature_refs,
).to_df()

# 显示文字：截至 `{as_of_date}`，`{len(sampled)}` 项资产的在线式快照：
print(f"Online-style snapshot for {len(sampled)} assets as of {as_of_date}:")
online_style.sort_values("symbol")


# %% [markdown]
# <a id="9-feature-registry-introspection"></a>
#
# ## 9. 检查特征登记表的内容
#
# 登记表是 Feast 对已声明资源的自身记录。操作员只需读回登记信息，就能回答“这个输出值来自哪里”，无须打开当初声明它的代码。它相当于 `05` 手工构建的数据沿革表在库中的实现。

# %%
registry_rows = []
for fv in store.list_feature_views():
    registry_rows.append(
        {
            "feature_view": fv.name,
            "entity": ", ".join(field.name for field in fv.entity_columns),
            "features": len(fv.features),
            "ttl": str(fv.ttl),
            "source_type": type(fv.batch_source).__name__,
        }
    )

registry_df = pd.DataFrame(registry_rows)
# 显示文字：Feast 特征登记表：
print("Feast Feature Registry:")
registry_df


# %% [markdown]
# <a id="10-clean-up"></a>
#
# ## 10. 清理
#
# 仓库写在临时目录中，删除该目录即可清理干净。生产登记表和在线存储会跨会话持久化，并由多个服务共同读取，这正是它们成为共享基础设施的重要原因。

# %%
shutil.rmtree(feast_tmp, ignore_errors=True)
# 显示文字：已清理临时 Feast 仓库：`{feast_tmp}`
print(f"Cleaned up temporary Feast repo: {feast_tmp}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 特征存储通过配置建立。实体、时间戳字段和有效期都由声明指定，其中一项配错，存储仍能运行并响应每个查询，却会给出错误结果。这就是检索之后还要核验结果的原因。
# 2. 选用一个能直接查阅其规则的实现，逐项核对特征，并将容差设得远低于正确连接可能产生的任何差异〔译注：按前文，正确连接应返回相同的值，差异为零，因此这里关于容差的表述按字面无法成立。〕。检查要发现的是取错行。由此造成的偏差取决于特征当天变动了多少，与舍入误差不同。
# 3. 选择两种实现按相同规则作答的查询来比较。特征存储会在有效期内沿用最近的值，精确键连接不会。若事件当天没有特征行，两者按各自的规则就会得出不同结果。因此，要先限定事件集，并打印剔除了哪些事件以及剔除原因。
# 4. 正确理解一致性与取得一致同样重要。结果一致说明两条路径为每个决策日期选中了同一个拟合版本。要证明选中的版本正确，还需依据折与日期的配对关系另行论证。
# 5. 使用库可以获得共享基础设施，但不能保证结果正确。Feast 提供登记表、在线存储和多团队隔离。使用者需要搭建相应设施，并按 Feast 的要求设置时间戳类型。`05` 无须这些准备，直接读取 Parquet 文件就能执行相同的检索。应根据所需能力作出选择。
#
# **已知局限**
#
# - 这里用 `get_historical_features` 模拟在线检索，为每个实体传入一个时间戳。这复现了请求结构，但未使用在线存储，因此没有测试物化任务，也没有检验在线与离线两层存储的一致性。这些正是实际运行的特征存储自身会发生故障的环节。
# - 登记表、在线存储和源数据副本都位于临时目录中，笔记本会删除该目录。生产环境的登记表会持久保存并由多个服务共享。它的治理作用很大程度上来自各服务读取同一份登记表。
# - 一致性检查仅覆盖一个案例的一段训练窗口。它表明两种实现对这些事件给出了相同结果。对于折的时间边界分布不同的窗口，这项检查无法证明 Feast 的声明正确。
#
# **下一步**：参阅 `06_mlflow_experiments`，了解如何使用 MLflow 跟踪实验。
