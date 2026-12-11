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
# <a id="ml-based-exit-signals-two-model-architecture"></a>
#
# # 基于机器学习的退出信号：双模型架构
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 演示一种双模型退出架构，将入场模型的置信度显式用作退出模型的特征，并同时根据 AUC 与实际交易路径指标，比较由此得到的决策规则和基本退出规则。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 基于共享的特征集，分别训练入场和退出预测模型。
# - 将入场概率加入退出模型，并解读其特征重要性。
# - 同时使用 AUC *和*实际交易路径指标评估退出逻辑。
# - 识别哪些架构调整虽然没有提高 AUC，却依然会改变交易行为。
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
#
# 第 19.7 节“在避免信息泄漏的情况下实施自适应风险控制”，图 19.5（给定信号强度时的障碍触及结果）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# 请先完成[退出策略 `02_exit_strategies`](02_exit_strategies.ipynb)，熟悉作为参照的规则型退出方案，包括固定止损、移动止损、根据波动率调整退出以及反复止损分析。本例在此基础上加入机器学习驱动的退出策略。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 训练遵循信息时间顺序的双模型架构，利用入场置信度决定退出时机。
"""Train a causal two-model architecture where entry confidence drives exit timing."""

from datetime import UTC, datetime, timedelta

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from matplotlib import pyplot as plt
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score

from data import load_crypto_perps
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
LGB_DEVICE = "cpu"
FORWARD_HOURS = 24
N_OOF_FOLDS = 5
N_IMPORTANCE_REPEATS = 5
TEST_FRACTION = 0.20
ENTRY_QUANTILE = 0.95
ENTRY_PROBABILITY_THRESHOLD = 0.5
PROBABILITY_BIN_WIDTH = 0.02
ENTRY_CONFIDENCE_DROP = 0.30

# %%
set_global_seeds(SEED)
OUTPUT_DIR = get_output_dir(19, "ml_exit_signals")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# 显示文字：请求的 LightGBM device_type：`{LGB_DEVICE}`。如果构建版本不支持相应的树学习器，fit() 会报错；下方还要将训练好的 booster 与该值核对，以防参数实际未传到模型。
print(
    f"LightGBM device_type requested: {LGB_DEVICE}. A build without that tree learner raises "
    "at fit(), and the booster is checked against this value below in case the parameter "
    "never reached it."
)

# %% [markdown]
# <a id="1-data-loading"></a>
#
# ## 1. 加载数据
#
# 使用 2023-01-01 起 BTC、ETH、SOL 三种加密资产永续合约的小时数据。由于波动率高、全天候交易，退出时机成为主要的风险控制手段，在这类市场中具有普遍意义。

# %%
ohlcv = load_crypto_perps(frequency="1h")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
START_DATE = "2023-01-01"

# 筛选数据
timestamp_dtype = ohlcv.schema["timestamp"]
start_ts = datetime.fromisoformat(f"{START_DATE}T00:00:00")
if getattr(timestamp_dtype, "time_zone", None):
    start_ts = start_ts.replace(tzinfo=UTC)

df = ohlcv.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(start_ts, dtype=timestamp_dtype))
)

# 显示文字：已加载 `{df['symbol'].n_unique()}` 个品种的 `{len(df):,}` 行数据
print(f"Loaded {len(df):,} rows for {df['symbol'].n_unique()} symbols")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown]
# **解读**：这里有意选取反映短期行情、波动较大的样本，使退出模型能从足够多的不利价格变动中学习。因此，加密资产永续合约适合用来对依据信号置信度决定退出时机的规则进行压力测试。

# %% [markdown]
# <a id="2-feature-engineering"></a>
#
# ## 2. 特征工程
#
# 为入场模型和退出模型构造技术特征。

# %% [markdown]
# 特征构建函数把动量、波动率、均值回归与成交量信号汇集到同一份表格数据中，供入场和退出两个模型共用。


# %%
def create_features(df: pl.DataFrame, forward_hours: int = 24) -> pl.DataFrame:
    # 中文说明
    # 构造入场和退出模型的特征。
    #
    # 特征重点反映动量、波动率与均值回归信号。
    """
    Create features for entry/exit models.

    Features focus on momentum, volatility, and mean reversion signals.
    """
    close = pl.col("close")
    returns = close.pct_change()
    feature_exprs = [
        returns.over("symbol").alias("ret_1h"),
        close.pct_change(4).over("symbol").alias("ret_4h"),
        close.pct_change(8).over("symbol").alias("ret_8h"),
        close.pct_change(24).over("symbol").alias("ret_24h"),
        close.pct_change(72).over("symbol").alias("ret_72h"),
        returns.rolling_std(24).over("symbol").alias("vol_24h"),
        returns.rolling_std(72).over("symbol").alias("vol_72h"),
        (
            returns.rolling_mean(14).over("symbol") / returns.abs().rolling_mean(14).over("symbol")
        ).alias("rsi_proxy"),
        (close / close.rolling_mean(24).over("symbol") - 1).alias("dist_ma24"),
        (close / close.rolling_mean(72).over("symbol") - 1).alias("dist_ma72"),
        (pl.col("volume") / pl.col("volume").rolling_mean(24).over("symbol")).alias("vol_ratio"),
        ((pl.col("high") - pl.col("low")) / close).alias("hl_range"),
        (((pl.col("high") - pl.col("low")) / close).rolling_mean(24).over("symbol")).alias(
            "hl_range_ma"
        ),
        close.pct_change(forward_hours).shift(-forward_hours).over("symbol").alias("fwd_return"),
        # 对每个品种计算真实的单步已实现收益：close[t] → close[t+1]。交易路径回测据此累积实际下一根 K 线的收益来计算已实现损益，避免将前瞻标签除以预测期 h 来代替单步收益。
        close.pct_change().shift(-1).over("symbol").alias("realized_ret_1step"),
    ]
    return df.sort(["symbol", "timestamp"]).with_columns(feature_exprs).drop_nulls()


# %%
# 构造特征
df_feat = create_features(df, forward_hours=FORWARD_HOURS)

# 定义特征列
FEATURE_COLS = [
    "ret_1h",
    "ret_4h",
    "ret_8h",
    "ret_24h",
    "ret_72h",
    "vol_24h",
    "vol_72h",
    "rsi_proxy",
    "dist_ma24",
    "dist_ma72",
    "vol_ratio",
    "hl_range",
    "hl_range_ma",
]

# 显示文字：特征数据集：`{len(df_feat):,}` 个样本
print(f"Feature dataset: {len(df_feat):,} samples")
df_feat.select(
    pl.len().alias("Samples"),
    pl.col("fwd_return").mean().alias("Mean forward return"),
    pl.col("fwd_return").std().alias("Forward-return volatility"),
    pl.col("fwd_return").quantile(0.05).alias("5th percentile"),
    pl.col("fwd_return").quantile(ENTRY_QUANTILE).alias("entry quantile"),
)

# %% [markdown]
# **解读**：前瞻收益分布的左右两侧都有足够厚的尾部，因此分别定义入场与退出标签有意义。在对称的高斯环境中，退出模型未必能提供多少额外信息。

# %% [markdown]
# <a id="3-chronological-split-and-train-only-labels"></a>
#
# ## 3. 按时间划分数据，仅用训练集确定标签
#
# 数据按时间划分，样本的最后一段用作测试区间。训练区间与测试区间之间留出 `FORWARD_HOURS` 的间隔。每个标签都要读取此后这么多个小时的数据，如果不留出间隔，最后几行训练样本的标签就会包含测试窗口内的结果。
#
# 入场阈值仅在训练区间估计，随后原样应用。正是这样的先后顺序使测试区间能够用于独立检验。如果看过测试数据后才挑选在这些数据上表现好的阈值，报告的就只是这一事后选择对测试数据的拟合效果。
#
# 这里只用一个固定的测试区间做一次演示，没有依据该区间做任何选择。该区间的样本量也不足以区分得分接近的两个模型。

# %%
timestamps = df_feat["timestamp"].unique().sort()
test_start = timestamps[int((1 - TEST_FRACTION) * len(timestamps))]
purge_start = test_start - timedelta(hours=FORWARD_HOURS)

train_df = df_feat.filter(pl.col("timestamp") < purge_start).sort(["timestamp", "symbol"])
test_df = df_feat.filter(pl.col("timestamp") >= test_start).sort(["timestamp", "symbol"])
embargo_rows = df_feat.filter(
    (pl.col("timestamp") >= purge_start) & (pl.col("timestamp") < test_start)
).height
entry_return_threshold = train_df["fwd_return"].quantile(ENTRY_QUANTILE)


# %% [markdown]
# 两份标签表都使用从训练集得到的同一个阈值构造。退出标签不须拟合阈值，只标记未来 24 小时的收益是否为负。


# %%
def add_labels(frame: pl.DataFrame, entry_threshold: float) -> pl.DataFrame:
    # 中文说明
    # 使用在此数据表之外学得的阈值，添加入场及退出标签。
    """Attach entry and exit labels using a threshold learned outside the frame."""

    return frame.with_columns(
        (pl.col("fwd_return") >= entry_threshold).cast(pl.Int8).alias("y_entry"),
        (pl.col("fwd_return") < 0).cast(pl.Int8).alias("y_exit"),
    )


# %%
train_df = add_labels(train_df, entry_return_threshold)
test_df = add_labels(test_df, entry_return_threshold)

X_train = train_df.select(FEATURE_COLS).to_numpy()
X_test = test_df.select(FEATURE_COLS).to_numpy()
y_entry_train = train_df["y_entry"].to_numpy()
y_entry_test = test_df["y_entry"].to_numpy()
y_exit_train = train_df["y_exit"].to_numpy()
y_exit_test = test_df["y_exit"].to_numpy()

split_summary = pl.DataFrame(
    {
        "Interval": ["Purged train", "Embargo", "Demonstration test"],
        "Start": [train_df["timestamp"].min(), purge_start, test_df["timestamp"].min()],
        "End": [train_df["timestamp"].max(), test_start, test_df["timestamp"].max()],
        "Rows": [train_df.height, embargo_rows, test_df.height],
    }
)
split_summary

# %%
label_summary = pl.DataFrame(
    {
        "Sample": ["Train", "Test"],
        "Entry positive share": [train_df["y_entry"].mean(), test_df["y_entry"].mean()],
        "Exit positive share": [train_df["y_exit"].mean(), test_df["y_exit"].mean()],
        "Train-only entry threshold": [entry_return_threshold, entry_return_threshold],
    }
)
label_summary

# %% [markdown]
# 三个品种统一按时间戳划分训练与测试区间。中间保留 24 小时的间隔，以防训练标签延伸到测试期；阈值与所有拟合得到的模型状态都不使用任何测试行。

# %% [markdown]
# <a id="4-train-entry-model"></a>
#
# ## 4. 训练入场模型
#
# 入场模型预测大幅正收益，即按 `ENTRY_QUANTILE` 规定的前瞻收益分布中最高的那一小部分。由于正类按定义就是稀有事件，模型的大部分能力用来学习普通 K 线的特征，因此几乎处处给出较低概率。
#
# 后续退出模型将使用入场概率作为输入。这里有一个陷阱：如果产生概率的模型曾用同一行数据拟合，那么这个概率就不同于上线后能在该行得到的预测。用它训练退出模型，将学到在实盘中不存在的关系。下面按扩展窗口计算折外预测，使训练集每行的入场概率均来自未见过该行的模型。与训练/测试集的主划分一样，每个折边界也要剔除可能重叠的样本。


# %%
def make_classifier(seed: int) -> lgb.LGBMClassifier:
    # 中文说明
    # 创建全笔记本统一使用、配置已固定的 LightGBM 分类器。
    """Create the pinned LightGBM classifier used throughout the notebook."""

    return lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=5,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        max_bin=255,
        importance_type="gain",
        device_type=LGB_DEVICE,
        n_jobs=1,
        verbosity=-1,
        random_state=seed,
        data_random_seed=seed,
        feature_fraction_seed=seed,
        bagging_seed=seed,
        extra_seed=seed,
    )


# %% [markdown]
# 直接通过训练后的 LightGBM booster 提取概率，使推断沿用指定的单线程路径，同时避免 sklearn 特征名称转换警告。


# %%
def predict_positive_probability(model: lgb.LGBMClassifier, features: np.ndarray) -> np.ndarray:
    # 中文说明
    # 预测二分类正类概率，避免 sklearn 的特征名称警告。
    """Predict binary positive-class probabilities without sklearn name warnings."""

    probability = np.asarray(model.booster_.predict(features, num_threads=1))
    if probability.shape != (len(features),) or not np.isfinite(probability).all():
        raise ValueError("binary LightGBM prediction must return one finite value per row")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("binary LightGBM probabilities must lie in [0, 1]")
    return probability


# %% [markdown]
# 扩展窗口的各验证块保持时间顺序。每折拟合数据的结束日期与该折验证块之间至少隔开一个标签预测期，确保训练增强退出模型时，每行的入场概率特征只使用当时可得的信息。


# %% [markdown]
# 每个验证块在时间戳上连续。该函数按数据表的字段类型转换边界，返回剔除边界重叠样本后的拟合集与指定范围内的验证集。


# %%
def chronological_fold_rows(
    ordered: pl.DataFrame,
    validation_times: list[datetime],
    label_horizon_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 返回某一折已剔除重叠期的拟合行，以及数据类型相容的验证行。
    """Return purged fit rows and dtype-safe validation rows for one fold."""

    timestamp_dtype = ordered.schema["timestamp"]
    validation_values = pl.Series("validation_timestamp", validation_times, dtype=timestamp_dtype)
    validation_start, validation_end = validation_values[0], validation_values[-1]
    fit_end = validation_start - timedelta(hours=label_horizon_hours)
    fit_rows = ordered.filter(pl.col("timestamp") < pl.lit(fit_end, dtype=timestamp_dtype))[
        "row_id"
    ].to_numpy()
    validation_rows = ordered.filter(
        (pl.col("timestamp") >= pl.lit(validation_start, dtype=timestamp_dtype))
        & (pl.col("timestamp") <= pl.lit(validation_end, dtype=timestamp_dtype))
    )["row_id"].to_numpy()
    if not len(fit_rows) or not len(validation_rows):
        raise ValueError("each OOF fold requires nonempty fit and validation rows")
    return fit_rows, validation_rows


# %% [markdown]
# 每个折外模型只用该折剔除重叠期后的拟合行来定义自身的稀有事件标签。这样，外层训练集中较晚的收益不会改变较早折的阈值或用于拟合的标签。


# %%
def fold_entry_labels(ordered: pl.DataFrame, fit_rows: np.ndarray) -> tuple[np.ndarray, float]:
    # 中文说明
    # 根据某折剔除重叠期后的拟合收益分布，构建二元入场标签。
    """Build binary entry labels from one fold's purged fit-return distribution."""

    fit_returns = ordered[fit_rows, "fwd_return"]
    threshold = float(fit_returns.quantile(ENTRY_QUANTILE))
    labels = (fit_returns >= threshold).cast(pl.Int8).to_numpy()
    if len(np.unique(labels)) != 2:
        raise ValueError("each OOF fit requires both entry-label classes")
    return labels, threshold


# %% [markdown]
# 折外预测的主流程只负责扩展时间折、在折内拟合标签、训练模型和将预测放回对应位置。


# %%
def chronological_oof_entry_probabilities(
    frame: pl.DataFrame,
    feature_cols: list[str],
    n_folds: int,
    label_horizon_hours: int,
    seed: int,
) -> tuple[np.ndarray, list[lgb.LGBMClassifier], list[float]]:
    # 中文说明
    # 为堆叠模型生成剔除边界重叠期的扩展窗口入场概率。
    """Generate purged expanding-window entry probabilities for stacking."""

    ordered = frame.sort(["timestamp", "symbol"]).with_row_index("row_id")
    unique_times = ordered["timestamp"].unique().sort().to_list()
    initial = max(int(0.4 * len(unique_times)), label_horizon_hours + 1)
    validation_blocks = [
        [unique_times[index] for index in block]
        for block in np.array_split(np.arange(initial, len(unique_times)), n_folds)
    ]
    features = ordered.select(feature_cols).to_numpy()
    oof = np.full(ordered.height, np.nan)
    models: list[lgb.LGBMClassifier] = []
    thresholds: list[float] = []

    for fold, validation_times in enumerate(validation_blocks):
        if not validation_times:
            continue
        fit_rows, validation_rows = chronological_fold_rows(
            ordered, validation_times, label_horizon_hours
        )
        fit_labels, fold_threshold = fold_entry_labels(ordered, fit_rows)
        model = make_classifier(seed + fold)
        model.fit(features[fit_rows], fit_labels)
        oof[validation_rows] = predict_positive_probability(model, features[validation_rows])
        models.append(model)
        thresholds.append(fold_threshold)

    if not models or np.isnan(oof).all():
        raise ValueError("chronological OOF construction produced no predictions")
    return oof, models, thresholds


# %%
entry_proba_oof, entry_fold_models, entry_fold_thresholds = chronological_oof_entry_probabilities(
    train_df,
    FEATURE_COLS,
    n_folds=N_OOF_FOLDS,
    label_horizon_hours=FORWARD_HOURS,
    seed=SEED,
)
meta_train_mask = np.isfinite(entry_proba_oof)
# 显示文字：按时序剔除重叠样本后的折外覆盖：`{len(entry_fold_models)}` 折，共覆盖 `{meta_train_mask.sum():,}`/`{len(meta_train_mask):,}` 行
print(
    f"Purged chronological OOF coverage: {meta_train_mask.sum():,}/{len(meta_train_mask):,} "
    f"rows across {len(entry_fold_models)} folds"
)
# 显示文字：折内入场阈值范围：`{min(entry_fold_thresholds):.6f}` 至 `{max(entry_fold_thresholds):.6f}`
print(
    f"Fold-local entry cutoffs: {min(entry_fold_thresholds):.6f} to "
    f"{max(entry_fold_thresholds):.6f}"
)

# %%
entry_model = make_classifier(SEED)
entry_model.fit(X_train, y_entry_train)
entry_model_device = str(entry_model.booster_.params.get("device_type", "")).lower()
if entry_model_device != LGB_DEVICE:
    raise RuntimeError(
        f"LightGBM device mismatch: required {LGB_DEVICE}, observed {entry_model_device or 'unset'}"
    )
# 显示文字：设备核验：LightGBM `{lgb.__version__}` 以所请求的 device_type=`{entry_model_device}` 训练了 booster；辅助线程数=1
print(
    f"Device check: LightGBM {lgb.__version__} trained the booster with "
    f"device_type={entry_model_device}, the value that was requested; helper threads=1"
)
entry_proba_test = predict_positive_probability(entry_model, X_test)

entry_auc = roc_auc_score(y_entry_test, entry_proba_test)
# 显示文字：入场模型 ROC AUC：`{entry_auc:.4f}`
print(f"Entry Model AUC-ROC: {entry_auc:.4f}")

# %% [markdown]
# **解读**：入场模型给出了衡量入场置信度的基准。它的 AUC 与特征排名有助于判断信号中是否有足够稳定的结构，值得作为退出模型的输入。

# %% [markdown]
# <a id="5-train-exit-model-basic"></a>
#
# ## 5. 训练基本退出模型
#
# 根据技术特征预测负收益。为公平比较，它与增强模型使用完全相同的训练行，即仅使用已有折外入场概率覆盖的行。

# %%
exit_model_basic = make_classifier(SEED + 100)
exit_model_basic.fit(X_train[meta_train_mask], y_exit_train[meta_train_mask])

exit_proba_basic = predict_positive_probability(exit_model_basic, X_test)

exit_auc_basic = roc_auc_score(y_exit_test, exit_proba_basic)
# 显示文字：基本退出模型 ROC AUC：`{exit_auc_basic:.4f}`
print(f"Basic Exit Model AUC-ROC: {exit_auc_basic:.4f}")

# %% [markdown]
# **解读**：在尚未加入入场置信度前，基本退出模型可以显示原始特征本身已包含多少有关不利价格变化的预测信息。

# %% [markdown]
# <a id="6-train-enhanced-exit-model"></a>
#
# ## 6. 训练增强退出模型
#
# 将入场模型的预测概率作为附加特征。这里的假设是，除了原始技术指标外，入场置信度的减弱还能提供关于不利价格变化的信息。训练时仅使用折外入场概率；测试概率由最终入场模型生成。

# %%
X_train_enhanced = np.column_stack([X_train[meta_train_mask], entry_proba_oof[meta_train_mask]])
X_test_enhanced = np.column_stack([X_test, entry_proba_test])

FEATURE_COLS_ENHANCED = FEATURE_COLS + ["entry_prediction"]

exit_model_enhanced = make_classifier(SEED + 200)
exit_model_enhanced.fit(X_train_enhanced, y_exit_train[meta_train_mask])

# 生成预测
exit_proba_enhanced = predict_positive_probability(exit_model_enhanced, X_test_enhanced)

# 评估。
exit_auc_enhanced = roc_auc_score(y_exit_test, exit_proba_enhanced)
improvement = (exit_auc_enhanced - exit_auc_basic) / exit_auc_basic * 100

# 显示文字：增强退出模型 ROC AUC：`{exit_auc_enhanced:.4f}`
print(f"Enhanced Exit Model AUC-ROC: {exit_auc_enhanced:.4f}")
# 显示文字：AUC 相对基本模型的变化：`{improvement:+.2f}`%
print(f"AUC delta vs basic:          {improvement:+.2f}%")

# %% tags=["results"]
# 显示文字：**解读**：增强退出模型的 AUC 为 `{exit_auc_enhanced:.3f}`，基本模型为 `{exit_auc_basic:.3f}`，相对变化 `{improvement:+.2f}`%。这些值只描述一个固定测试区间。两个模型均未依据此区间选出，而这一区间的规模不足以区分如此接近的两个 AUC。下文比较实际交易路径，是对执行行为的另一项独立诊断。
display(
    Markdown(
        f"""**Interpretation**: The enhanced exit AUC is {exit_auc_enhanced:.3f} versus
{exit_auc_basic:.3f} for the basic model, a relative change of {improvement:+.2f}%. These values
describe one fixed test interval. Neither model was selected on it, and an interval this size
cannot separate two AUCs this close.
The realized trade-path comparison below is a separate operational diagnostic."""
    )
)

# %% [markdown]
# <a id="7-model-comparison"></a>
#
# ## 7. 模型比较
#
# 汇总表将三个模型并列呈现，用来判断新增架构带来的收益是否配得上它的复杂度。

# %%
delta_label = f"AUC delta: {improvement:+.2f}%"
comparison_summary = pl.DataFrame(
    {
        "Model": ["Entry (Top 5%)", "Exit (Basic)", "Exit (Enhanced)"],
        "AUC-ROC": [entry_auc, exit_auc_basic, exit_auc_enhanced],
        "Features": [
            "Technical indicators",
            "Technical indicators only",
            "Technical + Entry Prediction",
        ],
        "Notes": [
            "Identify exceptional opportunities",
            "Baseline exit model",
            delta_label,
        ],
    }
)
comparison_summary

# %% tags=["results"]
# 显示文字：**解读**：入场 AUC 为 `{entry_auc:.3f}`；基本与增强退出模型的 AUC 分别为 `{exit_auc_basic:.3f}`、`{exit_auc_enhanced:.3f}`。AUC 衡量在固定测试区间中给各样本排序的能力，而第 9 节关注的是另一个问题：预先声明的退出规则会怎样改变实际持仓时间与单笔交易的复利收益。
display(
    Markdown(
        f"""**Interpretation**: Entry AUC is {entry_auc:.3f}; basic and enhanced exit AUC are
{exit_auc_basic:.3f} and {exit_auc_enhanced:.3f}. AUC measures ranking on the fixed test interval,
while Section 9 asks a different question: how the predeclared exit rules change realized holding
periods and compounded trade returns."""
    )
)

# %% [markdown]
# <a id="8-signal-analysis"></a>
#
# ## 8. 信号分析
#
# 入场信号与退出信号如何相互作用？

# %% [markdown]
# 入场标签标记稀有事件，因此要求预测概率超过一半才入场，是一道非常严格的筛选条件：只有模型认为这种罕见上涨“比不发生更可能发生”的 K 线才会通过。几乎没有 K 线能达标，这正是设计意图。策略牺牲覆盖率以提高精确率，让样本中的大多数时段保持空仓。

# %% [markdown]
# <a id="three-ways-to-say-get-out"></a>
#
# ### 三种发出退出指令的方式
#
# 下面比较的规则依据不同证据退出。第一种听从退出模型的判断。第二种关注的是*入场*模型：即使退出模型没有发出指令，只要入场置信度下降到持仓理由已不复存在，就退出。第三种在任意一个条件满足时退出。
#
# 第二种规则要求入场概率跌破 `ENTRY_CONFIDENCE_DROP`。这一水平远低于建仓阈值，所以它在问的是交易依据是否已经崩溃，而非仅仅有所减弱。

# %%
entry_threshold = ENTRY_PROBABILITY_THRESHOLD
exit_threshold = ENTRY_PROBABILITY_THRESHOLD
entry_confidence_drop = ENTRY_CONFIDENCE_DROP

# 对信号分类
entry_signal = entry_proba_test > entry_threshold
exit_signal_model = exit_proba_enhanced > exit_threshold
exit_signal_confidence = entry_proba_test < entry_confidence_drop

# 组合退出：退出模型指示退出，或入场置信度太低
exit_signal_combined = exit_signal_model | exit_signal_confidence

# %%
# 在此统一绑定两个比率，供表格、表后解释及要点回顾按名称读取。
confidence_fire_rate = exit_signal_confidence.mean()
combined_fire_rate = exit_signal_combined.mean()

signal_counts = pl.DataFrame(
    {
        "Rule": [
            f"Entry signal (p_entry > {entry_threshold})",
            f"Exit model (p_exit > {exit_threshold})",
            f"Confidence drop (p_entry < {entry_confidence_drop})",
            "Combined exit (OR)",
        ],
        "Count": [
            int(entry_signal.sum()),
            int(exit_signal_model.sum()),
            int(exit_signal_confidence.sum()),
            int(exit_signal_combined.sum()),
        ],
        "Share of bars": [
            f"{entry_signal.mean():.1%}",
            f"{exit_signal_model.mean():.1%}",
            f"{confidence_fire_rate:.1%}",
            f"{combined_fire_rate:.1%}",
        ],
    }
)
signal_counts

# %% tags=["results"]
# 显示文字：**解读**：置信度下跌条件在测试 K 线中的触发率为 `{confidence_fire_rate:.1%}`，组合规则的触发率为 `{combined_fire_rate:.1%}`。由于预测稀有事件的入场模型通常给出较低概率，大部分 K 线本来就低于置信度下跌阈值，所以该条件几乎一直触发，组合规则因而主要继承其行为，退出模型的作用很小。下一节将直接查看持有时间与交易收益，而不预设退出次数更多就更好。
display(
    Markdown(
        f"""**Interpretation**: The confidence-drop clause fires on
{confidence_fire_rate:.1%} of test bars and the combined rule fires on
{combined_fire_rate:.1%}. Because the rare-event entry model usually assigns low
probability, most bars sit below the confidence-drop level already, so that clause fires on nearly
everything and the combined rule inherits its behaviour rather than the exit model's. The next
section reads the holding periods and trade returns instead of assuming more exits are better."""
    )
)

# %% [markdown]
# <a id="9-backtest-simulation"></a>
#
# ## 9. 回测模拟
#
# 基于实际收益比较退出策略。


# %% [markdown]
# 信号在每根小时 K 线收盘时观测。在 t 时刻收盘入场，可获得从 t 收盘到 t+1 收盘的收益。在 u 时刻收盘退出，就不会获得从 u 到 u+1 的收益。按这一明确的事件顺序，持有 k 根 K 线就恰好包含 k 个单步收益。


# %%
def build_trade(
    symbol: str,
    entry_idx: int,
    exit_idx: int,
    timestamps: np.ndarray,
    returns: np.ndarray,
    exit_reason: str,
) -> dict:
    # 中文说明
    # 构造一笔从收盘价到收盘价的交易，将各期简单收益按复利累积。
    """Create one close-to-close trade with compounded simple returns."""

    path = returns[entry_idx:exit_idx]
    if not len(path) or np.any(path <= -1) or not np.isfinite(path).all():
        raise ValueError("a trade requires finite simple returns above -100%")
    return {
        "symbol": symbol,
        "entry_timestamp": timestamps[entry_idx],
        "exit_timestamp": timestamps[exit_idx],
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "return": np.prod(1 + path) - 1,
        "holding_bars": exit_idx - entry_idx,
        "exit_reason": exit_reason,
    }


# %% [markdown]
# 模拟器对每个品种单独处理，一个头寸不可能跨越不同资产的边界。如果样本结束仍有头寸，就按最后观测到的收盘价平仓，不虚构评估样本以后的收益。


# %% [markdown]
# 将汇总步骤独立出来，便于明确处理持有期限不同的交易，也避免将最终报告指标的计算埋在事件循环内。


# %%
def summarize_trades(trades: list[dict]) -> dict:
    # 中文说明
    # 汇总按复利累积的交易路径，不对持仓时间不等的交易做年化。
    """Summarize compounded trade paths without annualizing unequal horizons."""

    if not trades:
        return {
            "n_trades": 0,
            "mean_return": 0.0,
            "median_return": 0.0,
            "win_rate": 0.0,
            "avg_holding": 0.0,
            "signal_exits": 0,
            "timeout_exits": 0,
            "sample_end_exits": 0,
            "trades": [],
        }
    trade_returns = np.array([trade["return"] for trade in trades])
    return {
        "n_trades": len(trades),
        "mean_return": float(trade_returns.mean()),
        "median_return": float(np.median(trade_returns)),
        "win_rate": float((trade_returns > 0).mean()),
        "avg_holding": float(np.mean([trade["holding_bars"] for trade in trades])),
        "signal_exits": sum(trade["exit_reason"] == "signal" for trade in trades),
        "timeout_exits": sum(trade["exit_reason"] == "timeout" for trade in trades),
        "sample_end_exits": sum(trade["exit_reason"] == "sample_end" for trade in trades),
        "trades": trades,
    }


# %% [markdown]
# 事件循环只按品种处理入场、因信号或超时退出，以及样本期末平仓。


# %%
def simulate_strategy(
    symbols: np.ndarray,
    timestamps: np.ndarray,
    returns: np.ndarray,
    entry_signals: np.ndarray,
    exit_signals: np.ndarray,
    max_hold: int = 24,
) -> dict:
    # 中文说明
    # 按明确的收盘时点事件顺序独立模拟每个品种的路径。
    """Simulate independent symbol paths with explicit close-time event ordering."""

    lengths = {len(symbols), len(timestamps), len(returns), len(entry_signals), len(exit_signals)}
    if lengths != {len(returns)}:
        raise ValueError("strategy arrays must have equal length")
    trades: list[dict] = []

    for symbol in dict.fromkeys(symbols):
        symbol_rows = np.flatnonzero(symbols == symbol)
        position = False
        entry_idx = -1
        for i in symbol_rows:
            if not position and entry_signals[i]:
                position = True
                entry_idx = i
                continue
            if not position:
                continue
            holding_time = i - entry_idx
            if not (exit_signals[i] or holding_time >= max_hold):
                continue
            exit_reason = "signal" if exit_signals[i] else "timeout"
            trades.append(build_trade(symbol, entry_idx, i, timestamps, returns, exit_reason))
            position = False

        final_idx = symbol_rows[-1]
        if position and final_idx > entry_idx:
            trades.append(
                build_trade(symbol, entry_idx, final_idx, timestamps, returns, "sample_end")
            )

    return summarize_trades(trades)


# %% [markdown]
# 模型的预测沿用构造 `test_df` 时的行顺序；模拟器则需要重新按品种分组，以便让每个品种形成独立路径。在重新分组过程中保留显式行号，才能使预测始终跟随产生它的那根 K 线；若直接重排，可能在不报错的情况下将预测配给其他品种的 K 线。

# %%
bt_frame = test_df.with_row_index("model_row").sort(["symbol", "timestamp"])
bt_pos = bt_frame["model_row"].to_numpy()
bt_symbols = bt_frame["symbol"].to_numpy()
bt_timestamps = bt_frame["timestamp"].to_numpy()
actual_returns = bt_frame["realized_ret_1step"].to_numpy()
entry_signal_bt = entry_signal[bt_pos]
exit_basic_bt = (exit_proba_basic > ENTRY_PROBABILITY_THRESHOLD)[bt_pos]
exit_model_bt = exit_signal_model[bt_pos]
exit_confidence_bt = exit_signal_confidence[bt_pos]
exit_combined_bt = exit_signal_combined[bt_pos]

# 策略变体
strategies = {
    "No Exit Signal": simulate_strategy(
        bt_symbols,
        bt_timestamps,
        actual_returns,
        entry_signal_bt,
        np.zeros_like(entry_signal_bt, dtype=bool),
    ),
    "Basic Exit Model": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_basic_bt
    ),
    "Enhanced Exit Model": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_model_bt
    ),
    "Entry Confidence Drop": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_confidence_bt
    ),
    "Combined Exit": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_combined_bt
    ),
}

# %%
results_df = pl.DataFrame(
    [
        {
            "Strategy": name,
            **{key: value for key, value in result.items() if key != "trades"},
        }
        for name, result in strategies.items()
    ]
)
results_df

# %% tags=["results"]
best_mean_row = results_df.sort("mean_return", descending=True).row(0, named=True)
shortest_row = results_df.sort("avg_holding").row(0, named=True)
# 显示文字：**解读**：在这一固定测试区间，`{best_mean_row['Strategy']}` 的平均单笔复利收益最高（`{best_mean_row['mean_return']:.2%}`）；`{shortest_row['Strategy']}` 的平均持有期最短（`{shortest_row['avg_holding']:.1f}` 根小时 K 线）。这些是单一测试区间内交易层面的描述性指标，未做年化、也未扣除成本，不能据此估计策略能赚取的收益。
display(
    Markdown(
        f"""**Interpretation**: {best_mean_row["Strategy"]} has the highest mean compounded trade
return ({best_mean_row["mean_return"]:.2%}) on this fixed test interval. {shortest_row["Strategy"]}
has the shortest average holding period ({shortest_row["avg_holding"]:.1f} hourly bars). These are
descriptive trade-level metrics over a single test interval. They are not annualized, carry no
cost, and are not an estimate of what the strategy would earn."""
    )
)

# %% [markdown]
# <a id="10-visualization"></a>
#
# ## 10. 可视化
#
# 图表用于检验这个架构的行为能否解释。按分裂增益计算的特征重要性受到每次拟合抽到哪些行和特征的影响，因此需要汇总不同随机种子的多次重复结果。


# %%
def repeated_gain_importance(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    seed: int,
    repeats: int,
) -> pl.DataFrame:
    # 中文说明
    # 用多个随机种子重复拟合，估计归一化增益重要性的离散程度。
    """Estimate normalized gain importance dispersion across seeded repeats."""

    records = []
    for repeat in range(repeats):
        model = make_classifier(seed + repeat)
        model.fit(features, labels)
        gain = model.feature_importances_.astype(float)
        if not np.isfinite(gain).all() or gain.sum() <= 0:
            raise ValueError("gain importance must be finite with positive total")
        for feature, importance in zip(feature_names, 100 * gain / gain.sum(), strict=True):
            records.append({"feature": feature, "repeat": repeat, "importance": importance})

    return (
        pl.DataFrame(records)
        .group_by("feature")
        .agg(
            pl.col("importance").mean().alias("mean_importance"),
            pl.col("importance").std().fill_null(0).alias("std_importance"),
        )
        .sort("mean_importance")
    )


# %%
entry_importance = repeated_gain_importance(
    X_train,
    y_entry_train,
    FEATURE_COLS,
    seed=SEED + 300,
    repeats=N_IMPORTANCE_REPEATS,
)
enhanced_importance = repeated_gain_importance(
    X_train_enhanced,
    y_exit_train[meta_train_mask],
    FEATURE_COLS_ENHANCED,
    seed=SEED + 400,
    repeats=N_IMPORTANCE_REPEATS,
)
entry_prediction_rank = (
    enhanced_importance.sort("mean_importance", descending=True)
    .with_row_index("rank", offset=1)
    .filter(pl.col("feature") == "entry_prediction")["rank"]
    .item()
)

# %%
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Entry Model Features", "Enhanced Exit Model Features"]
)

entry_imp_plot = entry_importance.to_pandas()
_ = fig.add_trace(
    go.Bar(
        x=entry_imp_plot["mean_importance"],
        y=entry_imp_plot["feature"],
        error_x={"type": "data", "array": entry_imp_plot["std_importance"], "visible": True},
        orientation="h",
        marker_color=COLORS["blue"],
        name="Entry",
    ),
    row=1,
    col=1,
)

# %% [markdown]
# 第二幅图采用同样的归一化增益刻度，只突出显示作为堆叠输入的入场预测特征；最后为两图设置共同的轴范围和标题。

# %%
exit_imp_plot = enhanced_importance.to_pandas()
colors = [
    COLORS["amber"] if feature == "entry_prediction" else COLORS["blue"]
    for feature in exit_imp_plot["feature"]
]
fig.add_trace(
    go.Bar(
        x=exit_imp_plot["mean_importance"],
        y=exit_imp_plot["feature"],
        error_x={"type": "data", "array": exit_imp_plot["std_importance"], "visible": True},
        orientation="h",
        marker_color=colors,
        name="Exit",
    ),
    row=1,
    col=2,
)

importance_xmax = 1.1 * max(
    (entry_importance["mean_importance"] + entry_importance["std_importance"]).max(),
    (enhanced_importance["mean_importance"] + enhanced_importance["std_importance"]).max(),
)
fig.update_layout(
    title=(
        "Feature importance in the entry and enhanced exit models"
        f"<br><sup>Mean normalized gain across {N_IMPORTANCE_REPEATS} seeded repeats; "
        "error bars show ±1 SD</sup>"
    ),
    width=950,
    height=500,
    margin={"l": 120, "r": 40, "t": 110, "b": 70},
    showlegend=False,
)
# 显示文字：平均归一化增益重要性（%）
fig.update_xaxes(title_text="Mean normalized gain importance (%)", range=[0, importance_xmax])
# 显示文字：两幅水平条形图在共同的重要性尺度上，左侧展示入场模型，右侧展示增强退出模型。各特征按重要性降序排列，误差棒表示重复拟合之间的离散程度。两图的头号特征之后，重要性都迅速下降。右图突出显示的是作为堆叠输入的入场预测特征，它排在中段。
show_plotly_with_alt(
    fig,
    "Two panels of horizontal bars on a shared importance scale, the entry model on the left "
    "and the enhanced exit model on the right, each feature carrying an error bar for its "
    "repeat-to-repeat spread and the bars ordered from most important down. Both panels fall "
    "away steeply from their top feature. The stacked entry-prediction feature is highlighted "
    "in the right-hand panel, in the middle of that ordering rather than at either end.",
)

# %% tags=["results"]
# 显示文字：**解读**：在采用不同随机种子的 `{N_IMPORTANCE_REPEATS}` 次拟合中，`entry_prediction` 按平均归一化增益在增强退出模型中排名第 `{entry_prediction_rank}`。增益重要性是根据不纯度下降分摊给特征的一项指标，它既不表示方向，也不代表因果效应；误差棒显示不同次拟合的离散程度。
display(
    Markdown(
        f"""**Interpretation**: Across {N_IMPORTANCE_REPEATS} seeded fits,
`entry_prediction` ranks #{entry_prediction_rank} by mean normalized gain in the enhanced exit
model. Gain importance is an impurity-based allocation measure, not a signed or causal effect; the
error bars show its repeat-to-repeat dispersion."""
    )
)

# %%
# 信号分布
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Entry Signal Distribution", "Exit Signal Distribution"]
)

fig.add_trace(
    go.Histogram(
        x=entry_proba_test,
        xbins={"start": 0, "end": 1, "size": PROBABILITY_BIN_WIDTH},
        name="Entry probability",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)
fig.add_vline(x=entry_threshold, line_dash="dash", line_color=COLORS["amber"], row=1, col=1)

fig.add_trace(
    go.Histogram(
        x=exit_proba_enhanced,
        xbins={"start": 0, "end": 1, "size": PROBABILITY_BIN_WIDTH},
        name="Exit probability",
        marker_color=COLORS["slate"],
    ),
    row=1,
    col=2,
)
fig.add_vline(x=exit_threshold, line_dash="dash", line_color=COLORS["amber"], row=1, col=2)

# 显示文字：各模型的预测概率分布及决策阈值
fig.update_layout(
    title="Predicted probability by model, with each decision threshold",
    height=400,
    showlegend=False,
)
# 显示文字：预测概率
fig.update_xaxes(title_text="Predicted probability", range=[0, 1])
# 显示文字：测试 K 线数
fig.update_yaxes(title_text="Test bars (count)")
# 显示文字：两幅预测概率直方图使用相同的刻度与箱宽，左侧为入场模型，右侧为退出模型，各自用竖虚线标出决策阈值。入场预测高度集中在低概率区域，远未达到阈值就已近乎消失；退出预测则在自身阈值附近形成较宽的峰，阈值线穿过分布的主体。
show_plotly_with_alt(
    fig,
    "Two histograms of predicted probability sharing a scale and bin width, the entry model on "
    "the left and the exit model on the right, each with a dashed vertical line at its "
    "decision threshold. The entry distribution is pressed hard against the low end and decays "
    "away long before its threshold; the exit distribution is a broad hump centred close to "
    "its own threshold, so the line cuts through the bulk of it rather than past the tail.",
)

# %% [markdown]
# **解读**：两图共用箱宽与概率刻度。如果让各面板自行分箱，两个分布可能仅因画法不同而显得不一样，读者看到的差异就未必来自数据本身。

# %%
signal_quintile_breaks = np.quantile(entry_proba_test, [0.2, 0.4, 0.6, 0.8])
signal_quintile_labels = ["Q1 (Weak)", "Q2", "Q3", "Q4", "Q5 (Strong)"]
publication_df = pl.DataFrame(
    {
        "signal": entry_proba_test,
        "fwd_return": test_df["fwd_return"],
        "signal_quintile": [
            signal_quintile_labels[index]
            for index in np.digitize(entry_proba_test, signal_quintile_breaks)
        ],
    }
).with_columns(
    pl.when(pl.col("fwd_return") < 0)
    .then(pl.lit("Adverse move"))
    .when(pl.col("fwd_return") >= entry_return_threshold)
    .then(pl.lit("Strong upside"))
    .otherwise(pl.lit("Neutral"))
    .alias("outcome")
)

# %% [markdown]
# 按顺序将每个五分位组汇总为覆盖所有结果类别的占比，并保存生成正式图表所用的确切数据表。

# %%
plot_data = (
    publication_df.group_by("signal_quintile", "outcome")
    .len()
    .pivot(on="outcome", index="signal_quintile", values="len")
    .join(
        pl.DataFrame({"signal_quintile": signal_quintile_labels, "quintile_order": range(5)}),
        on="signal_quintile",
        how="right",
    )
    .fill_null(0)
    .sort("quintile_order")
    .with_columns(pl.sum_horizontal("Adverse move", "Neutral", "Strong upside").alias("total"))
    .with_columns(
        (100 * pl.col(outcome) / pl.col("total")).alias(outcome)
        for outcome in ["Adverse move", "Neutral", "Strong upside"]
    )
)

# 保存按五分位分组的结果占比，供图 19.5 的制图脚本使用。
plot_data.drop("quintile_order", "total").write_parquet(
    OUTPUT_DIR / "signal_quintile_outcomes.parquet"
)

# %%
strong_upside = plot_data["Strong upside"].to_numpy()
adverse_move = plot_data["Adverse move"].to_numpy()
strong_direction = (
    "rises monotonically" if np.all(np.diff(strong_upside) >= 0) else "is non-monotonic"
)
adverse_direction = "declines" if adverse_move[-1] < adverse_move[0] else "increases"
outcome_title = (
    "Stronger entry signals concentrate strong-upside outcomes"
    if np.all(np.diff(strong_upside) >= 0)
    else "Signal quintiles reveal non-monotonic outcome conditioning"
)

fig_pub, ax_pub = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
bottom = np.zeros(plot_data.height)
for label, color in zip(
    ["Adverse move", "Neutral", "Strong upside"],
    [COLORS["negative"], COLORS["silver_muted"], COLORS["positive"]],
    strict=False,
):
    values = plot_data[label].to_numpy()
    ax_pub.bar(
        plot_data["signal_quintile"].to_list(),
        values,
        bottom=bottom,
        label=label,
        color=color,
        edgecolor="white",
        linewidth=0.6,
    )
    bottom = bottom + values
# 显示文字：结果占比（%）
ax_pub.set_ylabel("Outcome share (%)")
# 显示文字：信号五分位组
ax_pub.set_xlabel("Signal quintile")
ax_pub.set_title(outcome_title)
ax_pub.set_ylim(0, 112)
ax_pub.set_yticks(range(0, 101, 20))
ax_pub.legend(loc="upper center", ncols=3, frameon=False)
# 显示文字：堆叠柱按信号五分位显示结果占比，每根柱分为不利变动、中性与强劲上涨。信号最弱组的强劲上涨占比几乎为零，随后随组别增强而稳定上升。不利变动的占比有不同的走势，在前四组上升，到最强组却回落，因此两种结果的占比并非简单此消彼长。
show_with_alt(
    fig_pub,
    "Stacked bars of outcome share by signal quintile, each bar split into adverse move, neutral "
    "and strong upside. The strong-upside band grows steadily across the quintiles from almost "
    "nothing in the weakest. The adverse-move band does not follow it: it rises over the first "
    "four quintiles and then falls back in the strongest, so the two bands are not simply "
    "trading off against each other.",
)

# %% tags=["results"]
# 显示文字：**解读**：从测试样本概率最低到最高的五分位组，强劲上涨占比从 `{strong_upside[0]:.1f}`% 到 `{strong_upside[-1]:.1f}`%，表现为 `{strong_direction}`；不利变动占比从 `{adverse_move[0]:.1f}`% 到 `{adverse_move[-1]:.1f}`%，表现为 `{adverse_direction}`。分组的切点根据图中这些测试预测概率本身估算，因此这些组别仅描述当前测试样本，未构成经独立验证的交易规则。
display(
    Markdown(
        f"""**Interpretation**: Across test-sample probability quintiles, the strong-upside share
{strong_direction} from {strong_upside[0]:.1f}% to {strong_upside[-1]:.1f}%. The adverse-move share
{adverse_direction} from {adverse_move[0]:.1f}% to {adverse_move[-1]:.1f}%. These are descriptive
test-sample bins whose cut points are estimated from the displayed test probabilities; they are not
an independently validated trading rule."""
    )
)

# %% [markdown]
# <a id="11-key-takeaways"></a>
#
# ## 11. 要点回顾

# %% tags=["results"]
takeaways = pl.DataFrame(
    {
        "Metric": [
            "Entry AUC",
            "Exit AUC (basic)",
            "Exit AUC (enhanced)",
            "AUC delta (enhanced − basic)",
            "Confidence-drop rule firing rate",
        ],
        "Value": [
            f"{entry_auc:.3f}",
            f"{exit_auc_basic:.3f}",
            f"{exit_auc_enhanced:.3f}",
            f"{(exit_auc_enhanced - exit_auc_basic):+.3f} ({improvement:+.2f}%)",
            f"{confidence_fire_rate:.1%} of bars",
        ],
    }
)
takeaways

# %% tags=["results"]
meta_train_rows = meta_train_mask.sum()
# 显示文字：剔除时间边界重叠的折外预测为 **`{meta_train_rows:,}` 行训练数据**提供了入场概率，产生各行概率的模型都未见过该行。基本与增强退出模型的 AUC 分别为 **`{exit_auc_basic:.3f}`** 和 **`{exit_auc_enhanced:.3f}`**。在测试区间，**`{best_mean_row['Strategy']}`** 的平均单笔复利收益最高，为 **`{best_mean_row['mean_return']:.2%}`**；**`{shortest_row['Strategy']}`** 的平均持有期最短，为 **`{shortest_row['avg_holding']:.1f}` 根 K 线**。
display(
    Markdown(
        f"The purged out-of-fold pass supplies an entry probability for "
        f"**{meta_train_rows:,} training rows** without any of them coming from a model that "
        f"saw its own row. Basic and enhanced exit AUC are **{exit_auc_basic:.3f}** and "
        f"**{exit_auc_enhanced:.3f}**. On the test interval, **{best_mean_row['Strategy']}** has "
        f"the highest mean compounded trade return at **{best_mean_row['mean_return']:.2%}**, and "
        f"**{shortest_row['Strategy']}** the shortest average hold at "
        f"**{shortest_row['avg_holding']:.1f} bars**."
    )
)

# %% [markdown]
# 1. **由另一个模型生成的特征必须来自样本外预测。** 退出模型将入场模型给出的概率作为输入。如果生成该概率的模型曾用这一行数据拟合，预测就会比生产环境中能得到的预测更准确，退出模型也会学着依赖实盘中达不到的准确度。采用扩展窗口，并在每个折边界剔除标签跨界的样本，才能使训练时的特征接近实盘特征。
#
# 2. **凡是前瞻标签可能跨越时间边界的地方，都要剔除相应的样本。** 训练集与测试集的分界处需要这样处理，折外预测中的每个折边界也一样，因为每折最后一行的标签会读取下一折的数据。
#
# 3. **更高的 AUC 不代表策略更好。** AUC 评估模型对所有 K 线的排序能力。交易规则依据阈值行动，持仓一段时间，其表现要用头寸的实际收益来衡量。两者可能向相反方向变化，因此这里同时报告两项结果，并直接比较逐笔交易收益。
#
# 4. **检查组合规则实际由什么条件触发。** 两个条件只要满足其一就退出，听起来像是兼顾了两者。如果其中一个条件在几乎每根 K 线上都满足，组合规则的行为就等同于这一条件，另一个条件没有贡献。置信度下跌条件就是如此，因为预测稀有事件的模型几乎处处都给出低概率。
#
# 5. **在训练数据上估计阈值并原样用于测试，才能构成检验。在测试数据上重新拟合阈值会使检验失效。** 这里的入场阈值取训练收益的一个分位数。如果在测试期重新计算，结果会更好看，却失去了检验意义。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一个固定测试区间，且只使用一次。其样本量不足以区分 AUC 到小数点后第三位才有差异的两个模型，这里也未估计差异中有多少来自抽样波动。
# - 未计入交易成本。各规则的主要差别是退出频率，而退出频率直接影响交易成本，因此计入成本后，规则的排名可能改变。
# - 信号分析的五分位切点根据图中展示的测试预测概率估计。这些分组描述的是当前样本，不能作为预先确定的规则应用于未来数据。
# - 入场策略有意只在少数时点开仓，样本期内大部分时间保持空仓。因此，逐笔交易均值仅基于相对少量的头寸。
#
# **下一步**：`09_deep_hedging` 用学习持仓数量的网络取代决定何时退出的规则。
#
# **书中对应位置**：第 19 章第 19.7 节。
