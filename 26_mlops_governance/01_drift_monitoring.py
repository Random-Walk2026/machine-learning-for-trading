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
# <a id="drift-monitoring-on-real-case-study-artifacts"></a>
#
# # 使用真实案例产物监测漂移
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中对应章节**：第 26 章，第 26.2-26.3 节
# **预备知识**：第 25 章的部署验证，以及基本性能指标。
#
# **学习目标**：
# - 使用总体稳定性指数和双样本 Kolmogorov-Smirnov 检验，
#   衡量模型上线以来特征分布的变化幅度。
# - 在计算任何漂移统计量之前验证传入的特征面板，
#   区分数据源故障与真实的市场变化。
# - 在滚动窗口内重新计算模型预测值与实际收益率的秩相关系数，
#   跟踪线上模型的预测是否仍有信息价值。
# - 将这些测量结果汇集到一个仪表板中，供交易团队查看，
#   再决定是否排查问题、降低风险敞口或重新训练模型。

# %%
# 中文说明
# 使用真实案例产物监测漂移：在真实留出集窗口上监测分布漂移和性能漂移。
"""Drift Monitoring on Real Case-Study Artifacts: distribution and performance drift on a real holdout window."""

# %% [markdown]
# <a id="settings"></a>
#
# ## 参数设置
#
# `CASE_STUDY_ID` 指定要监测哪个案例中已部署的模型。
#
# `LABEL` 指模型预测的收益率。留空时，从注册表中读取标签：选择磁盘上已有留出集预测结果的标签，如果多个标签符合条件，则优先采用案例配置的主标签。之所以读取而不手动填写，是因为这里只有留出集预测结果可用，而重建案例后，具备这类结果的标签可能会变。验证集预测结果覆盖的是选择模型时所用的交易日。如果监测这些结果，就会在模型正是为适应该窗口而被选中的那段时期做测量，并把结果称为漂移。
#
# 如果显式设置标签，就必须使用该标签。如果找不到相应预测结果，笔记本会停止运行，以免监测的收益期限与要求不符。
#
# `REFERENCE_START` 指定参考分布的起始日期，各项比较都以该分布为参照。留空时，起始日期由案例自身的折叠划分推导得出，无须手动填写。手动填入日期，相当于认定某一折的边界就在这一天。但重建案例时，各折边界会移动，同一个日期常量在新划分中的位置随之改变，笔记本却仍会照常报告参考窗口，不会提示变化。要手动固定起始日期，可将此参数设为日期字符串。
#
# `LOOKBACK_DAYS` 指定基线窗口和当前窗口的宽度，单位为交易日。63 个交易日相当于一个季度，既足以让滚动信息系数有参考价值，又足够短，可以在一个监测周期内察觉变化。
#
# `PSI_WATCH` 和 `PSI_ALERT` 是总体稳定性指数的两个常用阈值。两者都是约定值，并非估计值：总体稳定性指数没有零假设下的分布，因此它的任何阈值都不代表显著性水平。这些阈值可按分布变化的幅度给特征划分优先级，提示从哪里开始排查。
#
# `KS_WATCH_PVALUE` 是显著性水平，Kolmogorov-Smirnov 检验有明确的零假设。面对数万条日频观测，即使差异小到不足以采取行动，该检验也会拒绝零假设。因此，要把它与稳定性指数结合起来看，不能用它取代后者。`PSI_KS_FLOOR` 决定如何结合两者：只有稳定性指数也已偏离零、达到这一最低值时，K-S 检验拒绝零假设才会将特征列为关注对象。如果没有这个下限，在这样的样本量下，检验会敏感到几乎每个周期都将所有特征列为关注对象，而一个总在报警的监测系统最终无人查看。
#
# `IC_WATCH_DROP` 等参数规定了相对上线基线的变化阈值：信息系数和命中率看绝对降幅，均方误差看相对增幅。前两者采用绝对降幅，是因为系数接近零时，相对变化没有意义。第三项采用相对增幅，是因为平方误差没有天然的尺度。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
LABEL = None
REFERENCE_START = None
LOOKBACK_DAYS = 63
PSI_WATCH = 0.10
PSI_ALERT = 0.25
KS_WATCH_PVALUE = 0.05
PSI_KS_FLOOR = 0.02
IC_WATCH_DROP = 0.005
IC_ALERT_DROP = 0.01
MSE_WATCH_INCREASE = 0.05
MSE_ALERT_INCREASE = 0.10
SEED = 42

# %%
import json
import sqlite3
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from ml4t.diagnostic.validation import DataFrameValidator
from scipy import stats

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

# 只忽略指定的警告。如果一概忽略，读者需要看到的收敛警告和数值警告
# 也会被隐藏。
warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")

set_global_seeds(SEED)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"
REGISTRY_PATH = CASE_DIR / "run_log" / "registry.db"

FEATURE_COLUMNS = [
    "past_ret_21d",
    "vol_21d",
    "rsi_14",
    "volume_ratio",
    "garch_cond_vol",
]

# 显示文字：使用真实留出集数据监测漂移
print("Drift Monitoring on Real Holdout Data")
print("=" * 60)


# %% [markdown]
# <a id="1-load-the-real-monitoring-boundary"></a>
#
# ## 1. 加载实际监测边界
#
# *留出集*是案例预留的一段历史数据，在选择模型时始终不读取。对离线笔记本而言，这是最接近线上生产数据的数据：模型从未见过这段数据，因此它在这段时间的表现可以反映部署后的表现。窗口的起止日期和案例的主标签都取自案例自身的 `setup.yaml`，因此监测边界由案例声明，无须在本笔记本中另行指定。


# %%
def load_holdout_window(setup_path: Path) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    setup = yaml.safe_load(setup_path.read_text())
    evaluation = setup["evaluation"]
    return (
        pd.Timestamp(evaluation["holdout_start"]),
        pd.Timestamp(evaluation["holdout_end"]),
        str(setup["labels"]["primary"]),
    )


# %% [markdown]
# <a id="load-the-holdout-prediction-artifact"></a>
#
# ### 加载留出集预测产物
# 查找模型在留出集上运行所得预测结果的内容寻址哈希值。


# %%
def load_holdout_prediction_hash(
    registry_path: Path, preferred: str, required: bool
) -> tuple[str, str, str]:
    # 中文说明
    # 返回磁盘上某个留出集预测结果集的标签、预测哈希值和模型族。
    #
    # 只有在注册表中记为 ``split='holdout'`` 且已写入 Parquet 文件的预测结果集才符合条件。
    #
    # 当 *required* 为真时，表示调用方显式指定了 *preferred*，只能使用该标签。监测其他收益期限，即使仪表板上的结果正确，回答的也不是调用方提出的问题。当该参数为假时，*preferred* 来自案例配置，只表示优先选择。因此，任何已有留出集预测结果的标签都可接受，配置中的标签若符合条件则优先使用。
    """The label, prediction hash and model family of a holdout prediction set on disk.

    Only a prediction set the registry records as ``split='holdout'`` qualifies, and only
    one whose parquet has been written.

    When *required* is true, *preferred* was named explicitly and nothing else will do:
    monitoring a different return horizon than the one asked for would produce a dashboard
    that is correct about a question nobody asked. When it is false, *preferred* came from
    the case study's configuration and is a preference, so any label with a holdout
    prediction set is acceptable and the configured one wins if it has one.
    """
    query = """
        SELECT tr.label, ps.prediction_hash, tr.family
        FROM training_runs tr
        JOIN prediction_sets ps ON tr.training_hash = ps.training_hash
        WHERE ps.split = 'holdout' {label_filter}
        ORDER BY tr.label = ? DESC, tr.created_at DESC
    """
    pred_dir = registry_path.parent / "predictions"
    with sqlite3.connect(registry_path) as conn:
        rows = conn.execute(
            query.format(label_filter="AND tr.label = ?" if required else ""),
            (preferred, preferred) if required else (preferred,),
        ).fetchall()
    for label, pred_hash, family in rows:
        if (pred_dir / str(pred_hash) / "predictions.parquet").exists():
            return str(label), str(pred_hash), str(family)
    scope = f"for {preferred}" if required else "for any label"
    raise RuntimeError(
        f"{CASE_STUDY_ID} has no materialized holdout prediction set {scope}. Drift can "
        "only be measured against sessions the model was scored on out of sample, and "
        "this case study's holdout stage has not written one."
    )


# %%
holdout_start, holdout_end, configured_primary_label = load_holdout_window(SETUP_PATH)
monitored_label, holdout_run_hash, holdout_model_family = load_holdout_prediction_hash(
    REGISTRY_PATH, LABEL or configured_primary_label, required=LABEL is not None
)

_pred_check_path = CASE_DIR / "run_log" / "predictions" / holdout_run_hash / "predictions.parquet"
_pred_bounds = (
    pl.scan_parquet(_pred_check_path)
    .select(pl.min("timestamp").alias("start"), pl.max("timestamp").alias("end"))
    .collect()
    .row(0)
)
_pred_start, _pred_end = (pd.Timestamp(value) for value in _pred_bounds)
_label_bounds = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{monitored_label}.parquet")
    .filter(pl.col("timestamp").is_between(holdout_start.date(), holdout_end.date()))
    .select(pl.min("timestamp").alias("start"), pl.max("timestamp").alias("end"))
    .collect()
    .row(0)
)
_label_start, _label_end = (pd.Timestamp(value) for value in _label_bounds)
assert (_pred_start, _pred_end) == (_label_start, _label_end), (
    f"Holdout predictions cover {_pred_start.date()} to {_pred_end.date()}, "
    f"not all label-eligible sessions {_label_start.date()} to {_label_end.date()}"
)

# 显示文字：留出集窗口：`{holdout_start.date()}` 至 `{holdout_end.date()}`
print(f"Holdout window: {holdout_start.date()} to {holdout_end.date()}")
# 显示文字：留出集预测运行：`{holdout_run_hash}` (`{holdout_model_family}`, `{monitored_label}`)
print(f"Holdout prediction run: {holdout_run_hash} ({holdout_model_family}, {monitored_label})")


# %% [markdown]
# <a id="2-validate-incoming-features-before-measuring-drift"></a>
#
# ## 2. 在测量漂移前验证传入的特征
#
# 数据连接出错，或某个特征列全为空值，都可能呈现出类似漂移的现象。先验证数据，才能避免监测系统把数据管道故障误判为市场变化。


# %%
def validate_feature_data(features_df: pl.DataFrame, required_columns: list[str]) -> None:
    validator = DataFrameValidator(features_df)
    validator.check_empty().check_min_rows(min_rows=100).require_columns(required_columns)
    validator.check_nulls(columns=required_columns, allow_nulls=False)
    # 显示文字：已验证 `{len(features_df):,}` 行数据，涵盖 `{len(required_columns)}` 个受监测特征。
    print(f"Validated {len(features_df):,} rows across {len(required_columns)} monitored features.")


# %% [markdown]
# <a id="restrict-the-panel-to-the-sessions-the-model-was-evaluated-on"></a>
#
# ### 将面板限定在评估模型所用的交易日内
#
# 前推划分将历史数据分为若干折。在每一折中，模型用截止点之前的交易日数据拟合，再用紧随其后的交易日数据评分，后面这段时间就是该折的*验证窗口*。模型只在这些窗口和留出集内的交易日生成过样本外预测值，因此也只能在这些交易日上测量漂移。文件中的其余交易日都用于训练模型。
#
# `model_based.parquet` 为每个股票与日期的组合保存一行数据。如果文件还含有 `fold` 列，同一股票与日期的组合就会在每折各出现一次，取值由该折的变换产生，因此必须同时按窗口和折筛选。如果没有该列，仅凭日期范围即可选出相应行。


# %%
def evaluation_spans() -> tuple[list[tuple[object, object]], tuple[object, object]]:
    # 中文说明
    # 以日期范围表示的各个验证窗口和留出集。
    #
    # 这些范围由 `generate_cv_splits` 推导得出，建模笔记本也使用同一函数划分数据，无须在此手动填写。把边界写成常量，相当于对案例的折叠划分作了一个不会被复核的假设。如果重建案例时改用不同的折数，每个边界都会移动。
    """The validation windows and the holdout, as date ranges.

    Derived from `generate_cv_splits`, which is the same function the modelling
    notebooks split on, rather than typed here. A boundary written as a literal is a
    claim about the case study's fold geometry that nothing re-checks, and rebuilding
    the case study with a different number of folds moves every one of them.
    """
    timeline = (
        pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
        .select("timestamp")
        .unique()
        .collect()
    )
    splits = generate_cv_splits(timeline, case_study_id=CASE_STUDY_ID, label_buffer="1D")
    validation = [
        (pd.Timestamp(split["val_start"]).date(), pd.Timestamp(split["val_end"]).date())
        for split in splits
    ]
    return validation, (holdout_start.date(), holdout_end.date())


MODEL_BASED_PATH = CASE_DIR / "features" / "model_based.parquet"
FOLD_KEYED_ARTIFACT = "fold" in pl.scan_parquet(MODEL_BASED_PATH).collect_schema().names()


# %%
def folds_by_coverage(path, windows: list[tuple]) -> list[object]:
    # 中文说明
    # 按日期将每个评估窗口与产物中覆盖该窗口的折配对。
    #
    # 折标识符是写入方选定的标签，并非数据自身的属性。两种工具可能按相反的顺序为相同的折编号。这时，按标识符将已保存的折与新生成的折连接，会把每个日期配到错误的拟合状态，但由于两边的标识符都存在，连接仍会成功。按覆盖日期对两边分别排序再配对，无论文件写入时如何编号，结果都正确。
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


VALIDATION_SPANS, HOLDOUT_SPAN = evaluation_spans()
EVALUATION_SPANS = [*VALIDATION_SPANS, HOLDOUT_SPAN]
# 仅当产物中含有折标识符时才解析这些标识符。
EVALUATION_FOLDS = (
    folds_by_coverage(MODEL_BASED_PATH, EVALUATION_SPANS)
    if FOLD_KEYED_ARTIFACT
    else [None] * len(EVALUATION_SPANS)
)
# 按日期确定最新窗口。它在列表的哪一端取决于编号惯例，
# 日期本身则不受影响。
LAST_VALIDATION_SPAN = max(VALIDATION_SPANS)
# 显示文字：`{len(VALIDATION_SPANS)}` 个验证窗口，`{min(VALIDATION_SPANS)[0]}` 至 `{LAST_VALIDATION_SPAN[1]}`；留出集起始日期 `{HOLDOUT_SPAN[0]}`
print(
    f"{len(VALIDATION_SPANS)} validation windows, "
    f"{min(VALIDATION_SPANS)[0]} to {LAST_VALIDATION_SPAN[1]}; holdout {HOLDOUT_SPAN[0]}"
)

reference_start = REFERENCE_START or str(LAST_VALIDATION_SPAN[0])
# 显示文字：参考窗口始于 `{reference_start}`（最近一个验证窗口）
print(f"Reference window starts {reference_start} (latest validation window)")


# %%
def window_terms(clipped: list[tuple]) -> list[pl.Expr]:
    # 中文说明
    # 每个评估窗口对应一个判断条件，将它们用逻辑或合并为一个筛选条件。
    #
    # 如果产物不含折标识列，窗口只需一个日期范围即可确定。如果含有该列，窗口还要指定使用哪一折的拟合状态来评估这段日期，两项条件必须同时应用。同一股票在同一日期的值由每一折分别保存，仅按日期范围筛选会为每一折返回一行，却无法判断该选哪一行。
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
def load_temporal_panel(start_date: object, end_date: object, columns: list[str]) -> pl.DataFrame:
    # 中文说明
    # 返回指定日期范围内基于模型生成的特征，仅保留评估所用的交易日。
    #
    # 对所有窗口的并集只筛选一次，不逐个窗口取出数据框再拼接。拼接会悄无声息地重复计入两个窗口共同覆盖的日期，下面检查重复键的断言只能事后报告问题。使用单一筛选条件时，这个断言就能直接验证其原本要检查的条件：每个股票与日期的组合只对应一行。
    """Model-based features over the requested range, restricted to evaluated sessions.

    One filter over the union of the windows, not one frame per window concatenated. A
    concat double-counts any date two windows cover and would do it silently, so the
    duplicate-key assertion below could only report it after the fact; under a single
    filter it states what it is for, that one stock-date resolves to one row.
    """
    clipped = [
        (fold, max(start_date, span_start), min(end_date, span_end))
        for fold, (span_start, span_end) in zip(EVALUATION_FOLDS, EVALUATION_SPANS, strict=True)
        if span_start <= end_date and span_end >= start_date
    ]
    if not clipped:
        raise ValueError(
            f"No validation window and not the holdout covers {start_date}..{end_date}; "
            "the requested range lies outside every window this model was evaluated on"
        )
    result = (
        pl.scan_parquet(MODEL_BASED_PATH)
        .filter(pl.any_horizontal(*window_terms(clipped)))
        .select(["symbol", "timestamp", *columns])
        .collect()
        .sort(["timestamp", "symbol"])
    )
    duplicate_keys = result.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item()
    assert duplicate_keys is False, (
        "a stock-date resolved to more than one model-based row; the evaluation windows "
        "this notebook derived are not disjoint over the requested range"
    )
    return result


# %% [markdown]
# <a id="load-feature-panel"></a>
#
# ### 加载特征面板
# 在指定日期范围内，将金融特征与基于模型生成的特征这两组 Parquet 数据连接起来。


# %%
def load_feature_panel(start: str, end: str, feature_columns: list[str]) -> pl.DataFrame:
    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    financial_cols = [c for c in feature_columns if c != "garch_cond_vol"]
    model_cols = [c for c in feature_columns if c == "garch_cond_vol"]

    financial = (
        pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
        .filter(
            (pl.col("timestamp") >= pl.lit(start_date)) & (pl.col("timestamp") <= pl.lit(end_date))
        )
        .select(["symbol", "timestamp", *financial_cols])
    )
    model_based = load_temporal_panel(start_date, end_date, model_cols).lazy()

    return (
        financial.join(model_based, on=["symbol", "timestamp"], how="inner")
        .drop_nulls(feature_columns)
        .collect()
    )


# %% [markdown]
# <a id="load-holdout-predictions"></a>
#
# ### 加载留出集预测结果
# 读取留出集运行所生成的、按内容寻址的预测结果 Parquet 文件。


# %%
def load_holdout_predictions(run_hash: str) -> pl.DataFrame:
    pred_path = CASE_DIR / "run_log" / "predictions" / run_hash / "predictions.parquet"
    lf = pl.scan_parquet(pred_path)
    # 预测结果写入时可能采用两套列名，这里兼容两种命名。
    cols = lf.collect_schema().names()
    renames = {}
    if "actual" in cols and "y_true" not in cols:
        renames["actual"] = "y_true"
    if "prediction" in cols and "y_score" not in cols:
        renames["prediction"] = "y_score"
    if renames:
        lf = lf.rename(renames)
    return (
        lf.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col("symbol"),
            pl.col("y_score").alias("score"),
            pl.col("y_true").alias("actual_return"),
        )
        .collect()
        .sort(["timestamp", "symbol"])
    )


# %%
reference_features = load_feature_panel(
    reference_start, str(holdout_start.date() - pd.Timedelta(days=1)), FEATURE_COLUMNS
)
# 仅保留产物中位于已配置留出集窗口内的数据。
holdout_predictions = load_holdout_predictions(holdout_run_hash).filter(
    (pl.col("timestamp") >= holdout_start.date()) & (pl.col("timestamp") <= holdout_end.date())
)
holdout_dates = holdout_predictions.get_column("timestamp").unique().sort().to_list()
assert len(holdout_dates) >= 2 * LOOKBACK_DAYS, (
    "Holdout is too short for distinct monitoring windows"
)
launch_dates = holdout_dates[:LOOKBACK_DAYS]
current_window_dates = holdout_dates[-LOOKBACK_DAYS:]
current_window_start = pd.Timestamp(current_window_dates[0])
current_window_end = pd.Timestamp(current_window_dates[-1])
current_features = load_feature_panel(
    str(current_window_start.date()), str(current_window_end.date()), FEATURE_COLUMNS
)

validate_feature_data(current_features, FEATURE_COLUMNS)
validate_feature_data(reference_features, FEATURE_COLUMNS)

# 显示文字：参考特征数据行数：`{reference_features.height:,}`
print(f"Reference feature rows: {reference_features.height:,}")
# 显示文字：当前特征数据行数：   `{current_features.height:,}`
print(f"Current feature rows:   {current_features.height:,}")


# %% [markdown]
# <a id="3-feature-and-prediction-drift-diagnostics"></a>
#
# ## 3. 特征漂移与预测漂移诊断
#
# 参考集取自模型的最后一个验证窗口，也就是上线前最近一次对模型评分所用的历史时段。当前样本取自留出集中最近的 `LOOKBACK_DAYS` 个交易日。
#
# 这两个统计量回答不同的问题。总体稳定性指数先对参考样本分箱，再统计当前样本落入相同各箱的数量，最后对各箱的占比对数比值加权求和。它衡量分布变化的幅度，但这个量没有对应的零假设分布。双样本 Kolmogorov-Smirnov 检验取两个经验累积分布之间的最大差距，给出在两个样本来自同一分布的假设下，观测到至少这么大差距的概率。因此，指数说明变化有多大，检验则说明差异是否超出了抽样噪声。


# %%
def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> tuple[float, np.ndarray]:
    inner = np.linspace(reference.min(), reference.max(), n_bins + 1)[1:-1]
    bin_edges = np.concatenate([[-np.inf], inner, [np.inf]])
    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)
    ref_pct = ref_counts / len(reference) + epsilon
    cur_pct = cur_counts / len(current) + epsilon
    bin_psi = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(bin_psi)), bin_psi


# %% [markdown]
# <a id="drift-metric-container"></a>
#
# ### 漂移指标容器
# 使用带类型标注的容器，保存每个特征的漂移统计量和告警状态。


# %%
@dataclass
class DriftMetric:
    name: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    reference_mean: float
    current_mean: float
    status: Literal["OK", "WATCH", "ALERT"]


# %% [markdown]
# <a id="polars-to-numpy-helper"></a>
#
# ### 将 Polars 列转换为 NumPy 数组的辅助函数
# 提取单列，去除空值并转换为浮点型 NumPy 数组。


# %%
def to_numpy(frame: pl.DataFrame, column: str) -> np.ndarray:
    values = frame.get_column(column).drop_nulls().to_numpy()
    return np.asarray(values, dtype=float)


# %% [markdown]
# <a id="summarize-feature-drift"></a>
#
# ### 汇总特征漂移
# 对每个受监测特征计算 PSI 和 K-S 检验结果，并确定告警级别。


# %%
def summarize_feature_drift(
    reference_frame: pl.DataFrame,
    current_frame: pl.DataFrame,
    feature_columns: list[str],
) -> list[DriftMetric]:
    metrics: list[DriftMetric] = []
    for feature in feature_columns:
        reference = to_numpy(reference_frame, feature)
        current = to_numpy(current_frame, feature)
        psi, _ = compute_psi(reference, current)
        ks_stat, ks_pvalue = stats.ks_2samp(reference, current)
        if psi >= PSI_ALERT:
            status = "ALERT"
        elif psi >= PSI_WATCH or (psi >= PSI_KS_FLOOR and ks_pvalue < KS_WATCH_PVALUE):
            status = "WATCH"
        else:
            status = "OK"
        metrics.append(
            DriftMetric(
                name=feature,
                psi=psi,
                ks_stat=float(ks_stat),
                ks_pvalue=float(ks_pvalue),
                reference_mean=float(reference.mean()),
                current_mean=float(current.mean()),
                status=status,
            )
        )
    return metrics


# %%
feature_drift = summarize_feature_drift(reference_features, current_features, FEATURE_COLUMNS)
feature_drift_df = pd.DataFrame([metric.__dict__ for metric in feature_drift]).sort_values(
    "psi", ascending=False
)
feature_drift_df


# %%
baseline_predictions = (
    holdout_predictions.filter(pl.col("timestamp").is_in(launch_dates))
    .select("score")
    .to_series()
    .to_numpy()
)
recent_predictions = (
    holdout_predictions.filter(pl.col("timestamp").is_in(current_window_dates))
    .select("score")
    .to_series()
    .to_numpy()
)

prediction_psi, _ = compute_psi(baseline_predictions, recent_predictions)
prediction_ks = stats.ks_2samp(baseline_predictions, recent_predictions)

# 显示文字：预测值的 PSI：`{prediction_psi:.4f}`
print(f"Prediction PSI: {prediction_psi:.4f}")
# 显示文字：预测值的 K-S 检验 p 值：`{prediction_ks.pvalue:.4f}`
print(f"Prediction K-S p-value: {prediction_ks.pvalue:.4f}")


# %% [markdown]
# 要把两侧的结果结合起来看。稳定性指数最大的特征表明哪个输入变化最大；预测值的稳定性指数则表明，这样幅度的变化是否传导到了模型输出。
#
# 两侧的指数都是每次针对一个变量，按其自身的边际分布计算的。因此，当两侧结果不一致时，可以得出的结论有限。某个特征超过关注阈值而预测分布未变，可能是因为模型给该特征的权重较低，也可能是两个特征的变化在输出中相互抵消。更需要及时排查的是，预测值发生变化，而每个受监测特征看起来都很稳定。仅凭这一点无法断定原因在上游：当稳定特征*之间*的关系发生变化时，也会出现这种现象，而逐个比较特征无法发现这类变化。
#
# 受现有产物所限，两项比较使用的参考期也不同。留出集之前已有特征值，因此特征以模型的最后一个验证窗口为参照。预测值只在留出集内才有，因此其基线取自留出集的前 `LOOKBACK_DAYS` 个交易日。两侧变化只有方向可比，幅度不可比。
#
# 因此，结果不一致只能提示要检查哪些问题：特征间的依赖关系、模型对各输入的敏感程度，以及上游是否发生了变化。它本身无法确定其中哪一项是原因。


# %% [markdown]
# <a id="4-rolling-performance-diagnostics-on-the-holdout-stream"></a>
#
# ## 4. 留出集预测流的滚动性能诊断
#
# 留出集的前 63 个交易日用作上线基线。随后，监测会跟踪后续各个 63 天窗口的信息系数（IC）和命中率，看它们是否保持相近的表现。


# %%
daily_metrics = (
    holdout_predictions.group_by("timestamp")
    .agg(
        pl.corr("score", "actual_return", method="spearman").alias("ic"),
        ((pl.col("score") * pl.col("actual_return")) > 0).mean().alias("hit_rate"),
        ((pl.col("actual_return") - pl.col("score")) ** 2).mean().alias("mse"),
        pl.col("score").mean().alias("score_mean"),
        pl.col("score").std().alias("score_std"),
        pl.len().alias("n_assets"),
    )
    .sort("timestamp")
    .to_pandas()
)

ROLLING_IC = f"rolling_ic_{LOOKBACK_DAYS}"
ROLLING_HIT_RATE = f"rolling_hit_rate_{LOOKBACK_DAYS}"
ROLLING_MSE = f"rolling_mse_{LOOKBACK_DAYS}"
MIN_ROLLING_SESSIONS = LOOKBACK_DAYS // 3

daily_metrics["timestamp"] = pd.to_datetime(daily_metrics["timestamp"])
for source, rolled in (("ic", ROLLING_IC), ("hit_rate", ROLLING_HIT_RATE), ("mse", ROLLING_MSE)):
    daily_metrics[rolled] = (
        daily_metrics[source].rolling(LOOKBACK_DAYS, min_periods=MIN_ROLLING_SESSIONS).mean()
    )

baseline_slice = daily_metrics.iloc[:LOOKBACK_DAYS]
current_slice = daily_metrics.iloc[-LOOKBACK_DAYS:]

baseline_ic = baseline_slice["ic"].mean()
baseline_hit_rate = baseline_slice["hit_rate"].mean()
baseline_mse = baseline_slice["mse"].mean()
current_ic = current_slice["ic"].mean()
current_hit_rate = current_slice["hit_rate"].mean()
current_mse = current_slice["mse"].mean()

# %%
alert_rows = [
    {
        "metric": "prediction_distribution",
        "baseline": 0.0,
        "current": prediction_psi,
        "watch": PSI_WATCH,
        "alert": PSI_ALERT,
        "status": "ALERT"
        if prediction_psi >= PSI_ALERT
        else ("WATCH" if prediction_psi >= PSI_WATCH else "OK"),
    },
    {
        "metric": ROLLING_IC,
        "baseline": baseline_ic,
        "current": current_ic,
        "watch": baseline_ic - IC_WATCH_DROP,
        "alert": baseline_ic - IC_ALERT_DROP,
        "status": "ALERT"
        if current_ic < baseline_ic - IC_ALERT_DROP
        else ("WATCH" if current_ic < baseline_ic - IC_WATCH_DROP else "OK"),
    },
    {
        "metric": ROLLING_HIT_RATE,
        "baseline": baseline_hit_rate,
        "current": current_hit_rate,
        "watch": baseline_hit_rate - IC_WATCH_DROP,
        "alert": baseline_hit_rate - IC_ALERT_DROP,
        "status": "ALERT"
        if current_hit_rate < baseline_hit_rate - IC_ALERT_DROP
        else ("WATCH" if current_hit_rate < baseline_hit_rate - IC_WATCH_DROP else "OK"),
    },
    {
        "metric": ROLLING_MSE,
        "baseline": baseline_mse,
        "current": current_mse,
        "watch": baseline_mse * (1 + MSE_WATCH_INCREASE),
        "alert": baseline_mse * (1 + MSE_ALERT_INCREASE),
        "status": "ALERT"
        if current_mse > baseline_mse * (1 + MSE_ALERT_INCREASE)
        else ("WATCH" if current_mse > baseline_mse * (1 + MSE_WATCH_INCREASE) else "OK"),
    },
]

alert_table = pd.DataFrame(alert_rows)
alert_table


# %% [markdown]
# <a id="5-monitoring-dashboard"></a>
#
# ## 5. 监测仪表板
#
# 仪表板将特征漂移、输出漂移和滚动信号质量汇集在同一视图中。交易团队可以先查看该视图，再决定是否排查数据质量问题、降低风险敞口或启动模型更新。


# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"], constrained_layout=True)
ax1 = axes[0, 0]
colors = feature_drift_df["status"].map(
    {"OK": COLORS["blue"], "WATCH": COLORS["amber"], "ALERT": COLORS["negative"]}
)
ax1.bar(feature_drift_df["name"], feature_drift_df["psi"], color=colors)
ax1.axhline(PSI_WATCH, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Watch")
ax1.axhline(PSI_ALERT, color=COLORS["negative"], linestyle=":", linewidth=1, label="Alert")
# 显示文字：各特征的总体稳定性指数
# 显示文字：虚线表示关注和告警阈值
add_message_title(
    ax1, "Population stability index by feature", subtitle="Watch and alert thresholds dashed"
)
ax1.set_ylabel("PSI")
ax1.tick_params(axis="x", rotation=35)
ax1.legend()

ax2 = axes[0, 1]
# 显式指定分箱边界，规避 NumPy 2.2.x 中用整数指定箱数时的直方图回归缺陷
_lo = min(baseline_predictions.min(), recent_predictions.min())
_hi = max(baseline_predictions.max(), recent_predictions.max())
_edges = np.linspace(_lo, _hi, 41)
sns.histplot(
    baseline_predictions,
    bins=_edges,
    stat="density",
    color=COLORS["neutral"],
    alpha=0.45,
    ax=ax2,
)
sns.histplot(
    recent_predictions,
    bins=_edges,
    stat="density",
    color=COLORS["blue"],
    alpha=0.55,
    ax=ax2,
)
# 显示文字：上线窗口与最近窗口的预测得分密度对比
# 显示文字：每个窗口各含 `{LOOKBACK_DAYS}` 个交易日，使用相同的分箱
add_message_title(
    ax2,
    "Prediction score density, launch against latest window",
    subtitle=f"{LOOKBACK_DAYS} sessions each, shared bins",
)
# 显示文字：得分
ax2.set_xlabel("Score")
ax2.legend(["Launch baseline", f"Latest {LOOKBACK_DAYS} sessions"])

ax3 = axes[1, 0]
ax3.plot(daily_metrics["timestamp"], daily_metrics[ROLLING_IC], color=COLORS["blue"], linewidth=2)
# 显示文字：上线基线
ax3.axhline(
    baseline_ic, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Launch baseline"
)
# 显示文字：滚动横截面信息系数
# 显示文字：`{LOOKBACK_DAYS}` 个交易日的均值，虚线表示上线基线
add_message_title(
    ax3,
    "Rolling cross-sectional information coefficient",
    subtitle=f"{LOOKBACK_DAYS}-session mean, launch baseline dashed",
)
# 显示文字：横截面 IC
ax3.set_ylabel("Cross-sectional IC")
# 显示文字：留出集日期
ax3.set_xlabel("Holdout date")
ax3.legend()

ax4 = axes[1, 1]
ax4.plot(
    daily_metrics["timestamp"],
    daily_metrics[ROLLING_HIT_RATE],
    color=COLORS["copper"],
    linewidth=2,
)
ax4.axhline(
    baseline_hit_rate,
    color=COLORS["neutral"],
    linestyle="--",
    linewidth=1,
    label="Launch baseline",
)
# 显示文字：滚动方向命中率
add_message_title(
    ax4,
    "Rolling directional hit rate",
    subtitle=f"{LOOKBACK_DAYS}-session mean, launch baseline dashed",
)
# 显示文字：命中率 (%)
ax4.set_ylabel("Hit rate (%)")
ax4.set_xlabel("Holdout date")
format_pct_axis(ax4)
ax4.legend()

for axis in (ax3, ax4):
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# 显示文字：由四幅图组成的监测仪表板。左上：各受监测特征的总体稳定性指数柱状图，虚线表示关注阈值，点线表示告警阈值。右上：上线窗口与最近窗口的预测得分密度直方图叠加显示。左下：整个留出集上的滚动信息系数，以虚线标出的上线基线作对照。右下：相同日期上的滚动命中率，与其自身的上线基线对照。
show_with_alt(
    fig,
    "Four-panel monitoring dashboard. Top left: bar chart of the population stability index "
    "for each monitored feature, with dashed watch and dotted alert reference lines. Top "
    "right: overlaid density histograms of the launch-window and latest-window prediction "
    "scores. Bottom left: the rolling information coefficient across the holdout, against a "
    "dashed launch-baseline line. Bottom right: the rolling hit rate on the same dates, "
    "against its own launch baseline.",
)


# %% [markdown]
# 要对照阅读各图。上排回答分布是否发生了变化：左图指出哪些输入发生了变化，右图显示变化是否传导到了模型输出。下排回答模型是否仍然有效。这里的信息系数是每个交易日各股票的预测得分与相应实际收益率之间的 Spearman 秩相关系数。多空组合利用的正是这种排序能力。命中率则是模型正确预测涨跌方向的股票所占的比例。
#
# 受现有数据所限，两排图使用不同的参考期。留出集之前已有特征值，因此特征以模型的最后一个验证窗口为参照。预测值只在留出集内才有，因此其基线取自留出集的前 `LOOKBACK_DAYS` 个交易日。这里测得的特征变化与预测变化各有不同的起点，因此只有方向可比。
#
# 各图给出的信号可能不一致，此时需要说清楚这些差异能把排查范围缩小到什么程度。特征发生变化而输出分布保持稳定，可能是因为模型对这些特征赋予的权重较低，也可能是因为它们的变化相互抵消。因此，这种情况提示需要排查，不能据此认为什么都没发生。更需要及时排查的是，输出发生变化，而每个受监测特征看起来都很稳定：变化要么发生在监测范围之外，要么发生在特征之间的关系上，而逐个比较特征无法发现后一种变化。

# %% [markdown]
# <a id="persist-the-dashboards-inputs"></a>
#
# ### 保存仪表板的输入数据
#
# 上面的四幅图还要按印刷尺寸重新绘制，用作书中的图 26.2。在这里写出绘图所用的输入数据，之后就能利用已保存的数组重绘。

# %%
ARTIFACT_DIR = get_output_dir(26, "figure_26_2")

feature_drift_df[["name", "psi", "status"]].to_parquet(
    ARTIFACT_DIR / "feature_drift.parquet", index=False
)
np.save(ARTIFACT_DIR / "baseline_predictions.npy", baseline_predictions)
np.save(ARTIFACT_DIR / "recent_predictions.npy", recent_predictions)
daily_metrics[["timestamp", ROLLING_IC, ROLLING_HIT_RATE]].to_parquet(
    ARTIFACT_DIR / "daily_metrics.parquet", index=False
)
_ = (ARTIFACT_DIR / "scalars.json").write_text(
    json.dumps(
        {"baseline_ic": float(baseline_ic), "baseline_hit_rate": float(baseline_hit_rate)}, indent=2
    )
)


# %% [markdown]
# <a id="feature-drift-summary"></a>
#
# ### 特征漂移汇总

# %%
feature_drift_df[["name", "psi", "ks_pvalue", "status", "reference_mean", "current_mean"]]

# %% [markdown]
# <a id="alert-table"></a>
#
# ### 告警表

# %%
alert_table


# %% [markdown]
# 告警表将诊断结果转化为运行状态。每一行都列出上线基线值、当前窗口值以及判定状态所用的*两个*阈值，因此每种状态都能追溯到得出它的具体数值，无须凭主观判断。之所以同时列出两个阈值，是因为各行阈值的含义不同：预测分布使用总体稳定性指数的固定惯用阈值，而滚动指标则根据相对该指标自身上线基线的偏移来设定阈值。如果只设一个阈值列，每行就只能选取一个严重级别，读者无法从表中看出选的是哪一级。
#
# 这张表本身不触发重新训练。状态恶化说明出现了变化。可能的解释有三种：数据出了问题、市场发生变化，或模型性能衰退。区分三者需要不同的证据，应对方式也各不相同。用有故障的数据源重新训练，会让模型去拟合故障造成的异常。因此，这张表提供的是决策依据。只有确认数据完整性之后，才会在 [`03_safe_model_rollout`](03_safe_model_rollout.ipynb) 中执行决定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 在计算任何漂移统计量之前，先验证传入的特征面板。数据连接出错或某列全为空值，
#    会产生与市场状态变化相同的分布偏移，但这两种情况需要采取相反的应对措施。
# 2. 将稳定性指数和 Kolmogorov-Smirnov 检验结合起来解读。稳定性指数没有零假设分布，因此其阈值是约定值。
#    检验有零假设分布，在生产环境的样本量下，即使差异小到不足以采取行动，也会拒绝零假设。
# 3. 只在对模型进行样本外评分的交易日上测量漂移。将线上窗口与模型训练所用的交易日比较，
#    衡量的是训练集的特性，无法据此衡量漂移。
# 4. 分布漂移和性能衰退需要分别测量，两者可以独立变化。应跟踪输入分布、输出分布和
#    滚动信号质量，并对照解读它们给出的不一致信号。
#
# **已知局限**
#
# - 留出集窗口用来模拟线上数据。它只覆盖一个标的池的一段时期，
#   因此这里看似合理的阈值并未针对其他市场做过校准。
# - 稳定性指数按参考样本的分箱边界计算。如果某个特征的取值范围超出参考范围，
#   超出部分会集中落入最外侧的箱中，导致指数低估该特征的变化幅度。
# - 这里的每个统计量都只比较两个窗口，无法说明变化在两者之间的什么时候发生。
#   `02_online_drift_detection` 介绍了能够回答这一问题的检测方法。
# - 告警级别用于触发复核，并不直接决定行动。状态恶化时该怎么做，
#   取决于三种原因中哪一种导致了变化，而本笔记本并不判定具体原因。
#
# **下一步**：参见 `02_online_drift_detection`，了解如何在相同的验证数据流上使用序贯漂移检测器。
