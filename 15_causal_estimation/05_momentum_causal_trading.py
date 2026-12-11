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

# %% [markdown] tags=[]
# <a id="causal-analysis-for-trading-decisions-a-momentum-case-study"></a>
#
# # 用因果分析辅助交易决策：动量案例
#
# **第 15 章：使用机器学习估计因果效应**
# **Docker 镜像**：`ml4t`
#
# 本例把因果推断引入交易决策，考察策略进入留出期后，哪些问题能由因果分析回答，哪些仍需用实际策略表现判断。
#
# **对应章节**：第 15.4 节及其按市场状态设定仓位的案例。
#
# **研究问题**：动量对未来收益有因果效应吗？效应是否随波动率状态而变？
#
# **研究方法**：
# 1. 清楚划分训练集与测试集，避免前视偏差。
# 2. 仅用训练数据估计因果效应。
# 3. 在留出的测试期应用按市场状态确定的配置比例。
# 4. 与朴素基准和简单的替代策略比较。
# 5. 纳入交易成本。
#
# 本笔记本展示这一流程。在本份数据上，样本内的改善未能延续到留出期。这种结果很常见，也正是必须划分样本的原因。
#
# **学习目标**：
# - 仅用训练期数据估计因果效应，然后将其应用于留出期。
# - 区分因果估计能够确立的结论与据此回测能获得的收益。
# - 将特定市场状态下的效应转化为仓位，与完全不使用因果方法的基准比较。
#
# **前置条件**：DML 方法见 [`03_econml_dml`](03_econml_dml.ipynb)；须先通过特征流水线生成 ETF 建模数据集。
#
# <a id="causal-design-contract"></a>
#
# ## 因果分析设计
#
# | 要素 | 本笔记本的设定 |
# |---|---|
# | 观测单位 | ETF 建模面板中一只 ETF 在一个日期的一行记录 |
# | 处理变量 | `skip_recent_6_1` 动量（连续值） |
# | 结果变量 | `fwd_ret_21d`，未来 21 天收益 |
# | 控制变量（W） | `vol_21d`、`vol_63d`、`vol_126d`、`yield_curve_slope` |
# | 效应修饰变量（X） | `market_volatility`（SPY 的 63 天波动率）及高、低波动状态指标，使用 CausalForestDML |
# | 识别假设 | 给定四个控制变量后，选择取决于可观测因素；CATE 随已实现波动率平滑变化 |
# | 主要失效情形 | 未观测混杂、CATE 在样本外不能泛化、交易成本侵蚀收益 |
# | 估计目标 | CausalForestDML 给出的 ATE 与不同市场状态下的 CATE；下游规则以 CATE 的符号与幅度调节仓位 |

# %% [markdown] tags=[]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 准备工作与配置

# %% tags=[]
# 中文说明
# 用因果分析辅助交易决策：把基于 DML 的因果估计应用于动量交易策略。
"""Causal Analysis for Trading Decisions - apply DML-based causal estimates to a momentum trading strategy."""

import datetime
import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

import utils.style  # noqa: F401  # registers + activates the ml4t Plotly template
from utils.cv_splits import most_recent_split
from utils.modeling import load_modeling_dataset
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# 每次辅助模型拟合时，scikit-learn 都会重复提示，拟合使用带特征名的数据框，预测使用不带名称的数组。这是 EconML 的内部调用。收敛及数值警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# 尝试导入 EconML
try:
    from econml.dml import CausalForestDML, LinearDML

    ECONML_AVAILABLE = True
    # 显示文字：EconML 可用
    print("EconML available")
except Exception as e:
    # 显示文字：EconML 不可用（`{type(e).__name__}`：`{e}`）
    print(f"EconML unavailable ({type(e).__name__}: {e})")
    # 显示文字：使用以下命令安装或修复：uv pip install econml
    print("Install/fix with: uv pip install econml")
    ECONML_AVAILABLE = False

# %% tags=["parameters"]
# 配置
CASE_STUDY_ID = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
MAX_SYMBOLS = 0
SEED = 42
RETRAIN = True  # 从原始数据重新拟合；设为 False 时，复用自己先前生成的缓存
MAX_SAMPLES = 0

# 动量参数
FORWARD_DAYS = 21  # 前瞻收益期限（与标签一致）

# 策略参数
N_QUANTILES = 5  # 五分位数组合
# 一个日期至少要有这么多组完整配对，其横截面秩相关才值得计入 IC 均值；只有五只资产时，横截面信号容易被噪声支配。
MIN_IC_NAMES = 20

# 交易成本：流动性较好的 ETF 往返交易按 10 个基点
TRANSACTION_COST_BPS = 10

# DML 参数
CV_FOLDS = 5
RUN_TAG = "full"  # 缓存产物的后缀
SYMBOL_SUBSET = []
DML_NUISANCE_ESTIMATORS = 100
CF_MODEL_ESTIMATORS = 100
CF_FOREST_ESTIMATORS = 500

# %% tags=[]
set_global_seeds(SEED)

CACHE_TAG = RUN_TAG
OUTPUT_DIR = get_output_dir(15, "momentum_causal_trading")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DML_CACHE_PATH = OUTPUT_DIR / f"dml_artifacts_{CASE_STUDY_ID}_{PRIMARY_LABEL}_{CACHE_TAG}.json"

# 显示文字：动量因果交易策略的配置：
print("Momentum Causal Trading Configuration:")
# 显示文字：前瞻期限：`{FORWARD_DAYS}` 天
print(f"  Forward: {FORWARD_DAYS} days")
# 显示文字：交易成本：`{TRANSACTION_COST_BPS}` 个基点
print(f"  Transaction cost: {TRANSACTION_COST_BPS} bps")
# 显示文字：运行标签：`{RUN_TAG}`
print(f"  Run tag: {RUN_TAG}")
# 显示文字：是否重新训练 DML 并生成产物：`{RETRAIN}`
print(f"  Retrain DML artifacts: {RETRAIN}")

# %% [markdown] tags=[]
# <a id="2-load-etf-features-from-modeling-pipeline"></a>
#
# ## 2. 从建模流水线加载 ETF 特征
#
# 用 `load_modeling_dataset()` 从案例流水线加载预计算的动量特征（第 8 章）、时序特征（第 9 章）和标签。

# %% tags=[]
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)
splits = mds.splits

# 关键列
treatment_col = "skip_recent_6_1"  # 跳过最近一段的 6 个月动量
outcome_col = mds.label_col
date_col = mds.date_col

# 策略需要动量、波动率及市场状态
needed_cols = [
    date_col,
    "symbol",
    treatment_col,
    outcome_col,
    "vol_63d",
    "regime",
    "yield_curve_slope",
    "vol_21d",
    "vol_126d",
]

available = set(mds.dataset.columns)
analysis_cols = [c for c in needed_cols if c in available]

# 转换为 pandas 格式供后续分析
features_df = mds.dataset.select(analysis_cols).drop_nulls().sort(date_col)
# 显示文字：特征数据集：`{features_df.shape[0]:,}` 条观测，覆盖 `{features_df['symbol'].n_unique()}` 只 ETF
print(
    f"Feature dataset: {features_df.shape[0]:,} observations across {features_df['symbol'].n_unique()} ETFs"
)
# 显示文字：日期范围：`{features_df[date_col].min()}` 至 `{features_df[date_col].max()}`
print(f"Date range: {features_df[date_col].min()} to {features_df[date_col].max()}")

# 可选用较少的资产，加快运行
if SYMBOL_SUBSET:
    features_df = features_df.filter(pl.col("symbol").is_in(SYMBOL_SUBSET))
    # 显示文字：已缩减至 `{features_df['symbol'].n_unique()}` 项资产
    print(f"Reduced to {features_df['symbol'].n_unique()} assets")

# %% [markdown] tags=[]
# <a id="defining-the-market-volatility-regime"></a>
#
# ### 定义市场波动率状态
#
# 依据全市场波动率划分状态，使用 SPY 作为代理。这可能是混杂因素，也可能是效应修饰变量。


# %% tags=[]
def assign_volatility_regime(features_df, date_col, splits):
    # 中文说明
    # 利用留出期之前确定的阈值分配市场波动率状态标签。
    """Assign market volatility regime labels using pre-holdout thresholds."""
    if "regime" in features_df.columns:
        # 第 8 章的特征中已计算了市场状态。
        # 将数值状态映射为字符串标签，以供策略逻辑使用。
        # 有 SPY 时用 SPY；否则用当期横截面波动率中位数替代。
        if features_df.filter(pl.col("symbol") == "SPY").height > 0:
            market_vol = (
                features_df.filter(pl.col("symbol") == "SPY")
                .select([date_col, "vol_63d"])
                .rename({"vol_63d": "market_volatility"})
            )
            market_vol_source = "SPY"
        else:
            market_vol = (
                features_df.group_by(date_col)
                .agg(pl.col("vol_63d").median().alias("market_volatility"))
                .sort(date_col)
            )
            market_vol_source = "cross-sectional median"

        # 以时间上最靠后的折的验证起始日为边界；按窗口实际时间读取，避免依赖列表位置。
        holdout_boundary = datetime.date.fromisoformat(
            str(most_recent_split(splits)["val_start"])[:10]
        )

        # 仅用留出期以前的数据估计状态阈值
        train_market_vol = market_vol.filter(pl.col(date_col) < holdout_boundary)
        vol_values = train_market_vol["market_volatility"].drop_nulls().to_numpy()
        if len(vol_values) == 0:
            vol_values = (
                features_df.filter(pl.col(date_col) < holdout_boundary)["vol_63d"]
                .drop_nulls()
                .to_numpy()
            )
            market_vol_source = f"{market_vol_source} fallback"

        low_thresh = np.percentile(vol_values, 33)
        high_thresh = np.percentile(vol_values, 67)

        # 显示文字：状态阈值（来源=`{market_vol_source}`）：
        print(f"Regime thresholds (source={market_vol_source}):")
        # 显示文字：低波动：< `{low_thresh:.2%}`
        print(f"  Low volatility: < {low_thresh:.2%}")
        # 显示文字：高波动：> `{high_thresh:.2%}`
        print(f"  High volatility: > {high_thresh:.2%}")

        market_vol = market_vol.with_columns(
            pl.when(pl.col("market_volatility") < low_thresh)
            .then(pl.lit("low_vol"))
            .when(pl.col("market_volatility") > high_thresh)
            .then(pl.lit("high_vol"))
            .otherwise(pl.lit("mid_vol"))
            .alias("regime_label")
        )

        features_df = features_df.join(
            market_vol.select([date_col, "market_volatility", "regime_label"]),
            on=date_col,
            how="inner",
        )
    else:
        # 备用方案：根据 vol_63d 计算
        features_df = features_df.with_columns(
            pl.lit("mid_vol").alias("regime_label"),
            pl.col("vol_63d").alias("market_volatility"),
        )
    return features_df


features_df = assign_volatility_regime(features_df, date_col, splits)

# %% [markdown] tags=[]
# <a id="the-traintest-split"></a>
#
# ### 训练集与测试集的划分
#
# 使用建模流水线的前向滚动划分。
# 训练集：除最后一个验证期以外的所有折。
# 测试集：最后一个验证期（时间上最近的数据）。

# %% tags=[]
# 按窗口的实际时间找出最后一折，避免依赖列表位置。
_latest_split = most_recent_split(splits)
TRAIN_END = _latest_split["train_end"]
TEST_START = _latest_split["val_start"]

_train_end = datetime.date.fromisoformat(str(TRAIN_END)[:10])
_test_start = datetime.date.fromisoformat(str(TEST_START)[:10])
train_df = features_df.filter(pl.col(date_col) <= _train_end)
test_df = features_df.filter(pl.col(date_col) >= _test_start)

if MAX_SAMPLES and train_df.height > MAX_SAMPLES:
    # 显示文字：从 `{train_df.height:,}` 条训练记录中截取最近 `{MAX_SAMPLES:,}` 行
    print(f"Taking most recent {MAX_SAMPLES:,} training rows from {train_df.height:,}")
    train_df = train_df.tail(MAX_SAMPLES)

assert _train_end < _test_start, f"Train end {_train_end} must precede test start {_test_start}"
assert train_df[date_col].max() < test_df[date_col].min(), (
    "Train and test date ranges overlap - split logic is broken"
)

# 显示文字：训练集：`{len(train_df):,}` 条观测
print(f"\nTrain set: {len(train_df):,} observations")
# 显示文字：测试集：`{len(test_df):,}` 条观测
print(f"Test set:  {len(test_df):,} observations")
# 显示文字：训练期结束：`{TRAIN_END}`
print(f"Train end: {TRAIN_END}")
# 显示文字：测试期开始：`{TEST_START}`
print(f"Test start: {TEST_START}")

# 显示文字：市场状态分布（训练期）：
print("\nRegime distribution (TRAIN):")
print(train_df.group_by("regime_label").agg(pl.len().alias("count")))

# 显示文字：市场状态分布（留出期）：
print("\nRegime distribution (HOLDOUT):")
print(test_df.group_by("regime_label").agg(pl.len().alias("count")))

# %% [markdown] tags=[]
# <a id="3-training-period-estimate-causal-effects"></a>
#
# ## 3. 训练期：估计因果效应
#
# 所有因果模型都只在训练数据上拟合，得到的估计随后用于留出的测试期。

# %% tags=[]
print("\n" + "=" * 60)
print("TRAINING PERIOD ANALYSIS")
print("=" * 60)

train_pd = train_df.to_pandas()


def cross_sectional_ic(frame: pd.DataFrame) -> float:
    # 中文说明
    # 逐日计算横截面 Spearman 相关，再对日期取均值。
    #
    # 策略将每天的横截面按五分位分组，实际交易的关联发生在同一天的资产之间。若把所有“资产、日期”行汇集起来只算一个 Spearman 相关，会将这种关系与市场自身的时间序列混合，两者甚至未必同号。本例在每个日期内部排序；完整配对少于 `MIN_IC_NAMES` 的日期不计入。
    """Mean over dates of the cross-sectional Spearman correlation.

    The strategy sorts each date's cross-section into quintiles, so the association it
    trades is a within-date one. Pooling every symbol-date row into a single Spearman
    mixes that with the market's own time series, and the two need not even share a sign.
    Ranks are taken within a date, and dates with fewer than `MIN_IC_NAMES` complete pairs
    contribute nothing.
    """
    pairs = frame[[date_col, treatment_col, outcome_col]].dropna()
    per_date = pairs.groupby(date_col).apply(
        lambda g: (
            stats.spearmanr(g[treatment_col], g[outcome_col])[0]
            if len(g) >= MIN_IC_NAMES
            else np.nan
        ),
        include_groups=False,
    )
    return float(per_date.mean())


train_ic = cross_sectional_ic(train_pd)
# 显示文字：动量 IC（训练集）：`{train_ic:.4f}`
print(f"\nMomentum IC (train): {train_ic:.4f}")

# 显示文字：按市场状态划分的 IC（训练集）：
print("\nIC by Regime (train):")
for regime_label in ["low_vol", "mid_vol", "high_vol"]:
    regime_data = train_pd[train_pd["regime_label"] == regime_label]
    if len(regime_data) > 50:
        ic = cross_sectional_ic(regime_data)
        # 显示文字：`{regime_label}` 状态：信息系数 IC = `{ic:.4f}`（样本数 n=`{len(regime_data):,}`）
        print(f"  {regime_label}: IC = {ic:.4f} (n={len(regime_data):,})")

# %% [markdown] tags=[]
# <a id="estimating-the-effect-with-dml"></a>
#
# ### 使用 DML 估计效应
#
# 我们估计：
# 1. 平均处理效应（ATE），即总体动量效应。
# 2. 按市场状态划分的条件平均处理效应（CATE）。

# %% tags=[]
# 准备 DML 的训练数组
ate = None
ate_ci = (np.nan, np.nan)
naive_estimate = None
cate_by_regime = None
cate_std_by_regime = None

if ECONML_AVAILABLE:
    print("\n=== CAUSAL ANALYSIS (DML) ON TRAINING DATA ===\n")
    train_pd["regime_high"] = (train_pd["regime_label"] == "high_vol").astype(float)
    train_pd["regime_low"] = (train_pd["regime_label"] == "low_vol").astype(float)

    # 效应修饰变量（X）界定处理效应可能沿哪些变量变化。
    # 控制变量（W）是处理前混杂因素，用于对 Y 和 T 做残差化。
    # 混用二者会模糊 CATE 相对哪些变量发生变化，因此分别声明。
    effect_modifier_cols = ["market_volatility", "regime_high", "regime_low"]
    control_cols = [
        c for c in ["vol_21d", "vol_63d", "vol_126d", "yield_curve_slope"] if c in train_pd.columns
    ]

    Y_full = train_pd[outcome_col].values
    T_full = train_pd[treatment_col].values
    X_full = train_pd[effect_modifier_cols].values
    W_full = train_pd[control_cols].values if control_cols else np.zeros((len(Y_full), 0))

    valid_mask = ~(np.isnan(Y_full) | np.isnan(T_full) | np.any(np.isnan(X_full), axis=1))
    if W_full.shape[1] > 0:
        valid_mask &= ~np.any(np.isnan(W_full), axis=1)
    valid_idx = valid_mask
    Y = Y_full[valid_idx]
    T = T_full[valid_idx]
    X = X_full[valid_idx]
    W = W_full[valid_idx] if W_full.shape[1] > 0 else None
    train_pd_valid = train_pd.iloc[valid_idx].copy()
    # 显示文字：DML 样本量（训练集）：`{len(Y):,}` 条观测
    print(f"DML sample size (train): {len(Y):,} observations")
    # 显示文字：效应修饰变量（X）：`{effect_modifier_cols}`
    print(f"  Effect modifiers (X): {effect_modifier_cols}")
    # 显示文字：控制变量（W）：`{control_cols}`
    print(f"  Controls (W):         {control_cols}")
else:
    # 显示文字：跳过 DML 分析：EconML 不可用
    print("Skipping DML analysis - EconML not available")


# %% [markdown] tags=[]
# <a id="walk-forward-cross-fitting-splits"></a>
#
# ### 前向滚动交叉拟合划分
#
# 交叉拟合沿用本章流水线的前向滚动计划（`mds.splits`），仅取其中属于训练期的部分。不会回退到 sklearn 的 `TimeSeriesSplit`。


# %% tags=[]
def build_walk_forward_cv_splits(train_dates: pd.Series, valid_mask: np.ndarray) -> list:
    # 中文说明
    # 根据建模流水线的边界生成与 EconML 兼容的前向滚动划分。
    """Build EconML-compatible walk-forward splits from modeling pipeline boundaries."""
    train_dates = pd.to_datetime(train_dates)
    train_end_ts = pd.to_datetime(TRAIN_END)
    raw_splits = []

    for split in splits:
        val_end_ts = pd.to_datetime(split["val_end"])
        if val_end_ts > train_end_ts:
            continue

        train_mask = (train_dates >= split["train_start"]) & (train_dates <= split["train_end"])
        val_mask = (train_dates >= split["val_start"]) & (train_dates <= split["val_end"])
        train_idx = np.where(train_mask.to_numpy())[0]
        val_idx = np.where(val_mask.to_numpy())[0]
        if len(train_idx) > 0 and len(val_idx) > 0:
            raw_splits.append((train_idx, val_idx))

    if not raw_splits:
        raise ValueError("No walk-forward splits available for training period")

    raw_splits = raw_splits[-CV_FOLDS:]
    pos_map = np.full(len(valid_mask), -1, dtype=int)
    pos_map[np.flatnonzero(valid_mask)] = np.arange(valid_mask.sum())

    cv_splits = []
    for train_idx, val_idx in raw_splits:
        train_valid = pos_map[train_idx[valid_mask[train_idx]]]
        val_valid = pos_map[val_idx[valid_mask[val_idx]]]
        if len(train_valid) > 0 and len(val_valid) > 0:
            cv_splits.append((train_valid, val_valid))

    if not cv_splits:
        raise ValueError("No valid walk-forward splits after filtering missing rows")

    return cv_splits


# %% [markdown] tags=[]
# <a id="cached-dml-artifacts"></a>
#
# ### 缓存 DML 产物
#
# 因果森林的拟合开销较大，因此将估计结果写入与笔记本同目录的缓存。`RETRAIN` 默认为 `True`，也就是每次运行都从原始建模数据重新拟合，此时缓存只写不读。发布时呈现的结果必须能用随附代码复现；命中缓存不能证明复现成功，因为缓存的数值反映的是写入当时使用的估计器版本。
#
# 如果只修改下方策略代码，因果估计作为输入并未改变，可将它设为 `False`。缓存会记录构建时使用的效应修饰变量列和控制变量列，任一组发生变化就拒绝复用，避免默默给出另一种设定的结果；但它无法发现估计器内部实现已改变。

# %% tags=[]
DML_CACHE_SCHEMA = "v3_xw_wfcv"

need_dml_fit = False
if ECONML_AVAILABLE:
    need_dml_fit = RETRAIN or not DML_CACHE_PATH.exists()
    if not need_dml_fit:
        with open(DML_CACHE_PATH, encoding="utf-8") as f:
            cached = json.load(f)
        cached_schema = cached.get("schema_version")
        cached_x = cached.get("effect_modifier_cols")
        cached_w = cached.get("control_cols")
        if (
            cached_schema != DML_CACHE_SCHEMA
            or cached_x != effect_modifier_cols
            or cached_w != control_cols
        ):
            # 显示文字：缓存的 DML 产物采用了不同的 X／W 设定（字段模式=`{cached_schema}`），正在重新拟合。
            print(
                "Cached DML artifacts use a different X/W specification "
                f"(schema={cached_schema}); refitting."
            )
            need_dml_fit = True
        else:
            ate = float(cached["ate"])
            ate_ci = (float(cached["ate_ci"][0]), float(cached["ate_ci"][1]))
            naive_estimate = float(cached["naive_estimate"])
            cate_by_regime = {k: float(v) for k, v in cached["cate_by_regime"].items()}
            cate_std_by_regime = {k: float(v) for k, v in cached["cate_std_by_regime"].items()}
            # 显示文字：已从 `{DML_CACHE_PATH}` 加载缓存的 DML 产物
            print(f"Loaded cached DML artifacts from {DML_CACHE_PATH}")
    if need_dml_fit:
        # 显示文字：重新拟合 DML（缓存未命中或 RETRAIN=True）：`{DML_CACHE_PATH.name}`
        print(f"Refitting DML (cache miss or RETRAIN=True): {DML_CACHE_PATH.name}")


# %% [markdown] tags=[]
# <a id="fitting-lineardml-and-causalforestdml"></a>
#
# ### 拟合 LinearDML 与 CausalForestDML

# %% tags=[]
if ECONML_AVAILABLE and need_dml_fit:
    from sklearn.linear_model import LinearRegression

    wf_cv = build_walk_forward_cv_splits(train_pd[date_col], valid_idx)
    # 显示文字：使用 `{len(wf_cv)}` 个前向滚动折进行 EconML 交叉拟合
    print(f"Using {len(wf_cv)} walk-forward folds for EconML cross-fitting")

    n_est = DML_NUISANCE_ESTIMATORS
    dml = LinearDML(
        model_y=GradientBoostingRegressor(n_estimators=n_est, max_depth=3, random_state=SEED),
        model_t=GradientBoostingRegressor(n_estimators=n_est, max_depth=3, random_state=SEED),
        cv=wf_cv,
        random_state=SEED,
    )
    # 显示文字：正在用训练数据拟合 LinearDML……
    print("Fitting LinearDML on training data...")
    dml.fit(Y, T, X=X, W=W)
    # 存在效应修饰变量时，ATE 是训练样本中各个 CATE 的均值。
    ate = float(dml.ate(X=X))
    ate_ci_raw = dml.ate_interval(X=X, alpha=0.05)
    ate_ci = (float(ate_ci_raw[0]), float(ate_ci_raw[1]))

    naive_model = LinearRegression()
    naive_model.fit(T.reshape(-1, 1), Y)
    naive_estimate = float(naive_model.coef_[0])


# %% tags=[]
if ECONML_AVAILABLE and need_dml_fit:
    cf = CausalForestDML(
        model_y=GradientBoostingRegressor(
            n_estimators=CF_MODEL_ESTIMATORS,
            max_depth=3,
            random_state=SEED,
        ),
        model_t=GradientBoostingRegressor(
            n_estimators=CF_MODEL_ESTIMATORS,
            max_depth=3,
            random_state=SEED,
        ),
        n_estimators=CF_FOREST_ESTIMATORS,
        max_depth=5,
        cv=wf_cv,
        random_state=SEED,
    )
    # 显示文字：正在训练数据上通过前向滚动交叉拟合训练 CausalForestDML……
    print("Fitting CausalForestDML on training data with walk-forward cross-fitting...")
    cf.fit(Y, T, X=X, W=W)
    train_pd_valid["cate"] = cf.effect(X=X)
    cate_by_regime = train_pd_valid.groupby("regime_label")["cate"].mean().to_dict()
    cate_std_by_regime = train_pd_valid.groupby("regime_label")["cate"].std().to_dict()

    dml_payload = {
        "schema_version": DML_CACHE_SCHEMA,
        "effect_modifier_cols": effect_modifier_cols,
        "control_cols": control_cols,
        "ate": ate,
        "ate_ci": [ate_ci[0], ate_ci[1]],
        "naive_estimate": naive_estimate,
        "cate_by_regime": {k: float(v) for k, v in cate_by_regime.items()},
        "cate_std_by_regime": {k: float(v) for k, v in cate_std_by_regime.items()},
    }
    with open(DML_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(dml_payload, f, indent=2)
    # 显示文字：已将 DML 产物保存至 `{DML_CACHE_PATH}`
    print(f"Saved DML artifacts to {DML_CACHE_PATH}")


# %% [markdown] tags=[]
# <a id="the-ate-and-the-cate-by-regime"></a>
#
# ### ATE 与各市场状态的 CATE

# %% tags=[]
if ECONML_AVAILABLE:
    bias_pct = (naive_estimate - ate) / abs(ate) * 100 if ate else 0.0
    # 显示文字：平均处理效应（ATE）：`{ate:.6f}`
    print(f"\nAverage Treatment Effect (ATE): {ate:.6f}")
    print(f"  95% CI: [{ate_ci[0]:.6f}, {ate_ci[1]:.6f}]")
    # 显示文字：朴素 OLS：`{naive_estimate:.6f}`（偏差：`{bias_pct:.1f}`%）
    print(f"  Naive OLS: {naive_estimate:.6f} (bias: {bias_pct:.1f}%)")
    # 显示文字：各市场状态的条件平均处理效应（CATE）：
    print("Conditional Average Treatment Effect (CATE) by Regime:")
    for regime_label in ["low_vol", "mid_vol", "high_vol"]:
        regime_cate = cate_by_regime.get(regime_label, 0.0)
        regime_std = cate_std_by_regime.get(regime_label, 0.0)
        # 显示文字：`{regime_label}`：CATE = `{regime_cate:.6f}`（标准差：`{regime_std:.6f}`）
        print(f"  {regime_label}: CATE = {regime_cate:.6f} (std: {regime_std:.6f})")

# %% [markdown] tags=[]
# <a id="4-define-trading-strategies"></a>
#
# ## 4. 定义交易策略
#
# 比较三种策略：
# 1. **朴素策略**：在所有市场状态保持相同的动量敞口。
# 2. **因果估计策略**：根据训练期估计的 CATE 调节敞口。
# 3. **简单经验规则**：在高波动状态减少敞口，不采用因果估计。
#
# <a id="where-the-heuristic-factors-come-from"></a>
#
# ### 经验规则的缩放系数来自哪里？
#
# `SIMPLE_HEURISTIC` 反映的是从业者的直觉，并非从数据估计：平静市场增加敞口，中间状态保持中性，高波动时削减敞口，因为业界通常认为动量在危机中容易失效。下文打印这些系数。经验规则几乎没有构建成本，正好给因果策略提供需要超越的基准；两者的比较决定引入因果方法在这里是否值得。

# %% tags=[]
MIN_SCALING_FLOOR = 0.5
MAX_SCALING_CAP = 1.5
SHRINKAGE = 0.5


def compute_regime_scaling(
    cate_by_regime: dict,
    cate_std_by_regime: dict | None = None,
) -> dict:
    # 中文说明
    # 根据信噪比，将 CATE 估计转换为各状态的缩放系数。
    #
    # 每个系数都综合训练期 CATE 的符号和幅度，以及用该状态内标准差衡量的估计不确定性。估计较弱或噪声较大的状态将向中性敞口收缩，输出限制在 [MIN_SCALING_FLOOR, MAX_SCALING_CAP] 内。
    #
    # 各状态统一按同一种单位评分。只要有一个状态的标准差可用，就以其他可用标准差的中位数填补缺失或为零的值，使所有得分都表示信噪比。只有所有状态都没有可用标准差时，才全部改用原始点估计，避免 max_abs_score 将信噪比与原始 CATE 混在一起相除。
    """Convert CATE estimates to regime scaling factors using signal-to-noise.

    Each regime's factor combines the sign and magnitude of the training-period CATE with
    the estimation uncertainty, measured by the within-regime standard deviation. A regime
    whose estimate is weak or noisy is shrunk toward neutral exposure; the output is clipped
    to [MIN_SCALING_FLOOR, MAX_SCALING_CAP].

    Every regime is scored in the same unit. When at least one regime has a usable standard
    deviation, a missing or zero one is imputed with the median of the others, so all scores
    are signal-to-noise ratios. Only when no regime has a usable standard deviation does the
    function fall back to raw point estimates, and then for every regime at once, so
    ``max_abs_score`` never divides a signal-to-noise ratio by a raw CATE.
    """
    if not cate_by_regime:
        return {"low_vol": 1.0, "mid_vol": 1.0, "high_vol": 1.0}

    # 各状态按同一量纲评分，其重要性见上文说明。
    stds = cate_std_by_regime or {}
    usable_stds = [float(s) for s in stds.values() if np.isfinite(s) and s > 0]
    median_std = float(np.median(usable_stds)) if usable_stds else None

    signal_to_noise: dict[str, float] = {}
    for regime, cate in cate_by_regime.items():
        std = stds.get(regime, np.nan)
        if median_std is None:
            # 各状态均没有可用标准差，全部改用原始点估计。
            signal_to_noise[regime] = float(cate)
        elif not np.isfinite(std) or std <= 0:
            signal_to_noise[regime] = float(cate) / median_std
        else:
            signal_to_noise[regime] = float(cate) / float(std)

    max_abs_score = max(abs(v) for v in signal_to_noise.values())
    if max_abs_score == 0:
        return {regime: 1.0 for regime in cate_by_regime}

    scaling: dict[str, float] = {}
    for regime, score in signal_to_noise.items():
        raw_scale = 1.0 + SHRINKAGE * (score / max_abs_score)
        scaling[regime] = float(np.clip(raw_scale, MIN_SCALING_FLOOR, MAX_SCALING_CAP))

    return scaling


NAIVE_SCALING = {"low_vol": 1.0, "mid_vol": 1.0, "high_vol": 1.0}
SIMPLE_HEURISTIC = {"low_vol": 1.2, "mid_vol": 1.0, "high_vol": 0.6}

if ECONML_AVAILABLE and cate_by_regime:
    CAUSAL_SCALING = compute_regime_scaling(cate_by_regime, cate_std_by_regime)
else:
    CAUSAL_SCALING = SIMPLE_HEURISTIC

# 显示文字：策略缩放系数：
print("Strategy Scaling Factors:")
print(f"  Naive:     {NAIVE_SCALING}")
print(f"  Causal:    {CAUSAL_SCALING}")
print(f"  Heuristic: {SIMPLE_HEURISTIC}")


# %% [markdown] tags=[]
# <a id="backtest-helpers"></a>
#
# ### 回测辅助函数
#
# 动量回测所需的辅助函数包括五分位分组、仓位加权收益及按换手计算交易成本。


# %% tags=[]
def _assign_quintiles(frame, treatment_col, n_quantiles):
    # 中文说明
    # 在每行所属日期的横截面内计算其五分位组别。
    """Quintile rank of each row within its own date's cross-section."""

    def bucket(values):
        try:
            return pd.qcut(
                values,
                q=n_quantiles,
                labels=range(1, n_quantiles + 1),
                duplicates="drop",
            ).astype(float)
        except ValueError:
            # 该日不同取值的数量少于分组数；全部放入居中组，两边都不持仓。
            return pd.Series(float(n_quantiles // 2 + 1), index=values.index)

    return frame.groupby(date_col)[treatment_col].transform(bucket)


# %% [markdown] tags=[]
# 将原始多空仓位换算为按总敞口归一化的组合权重，让按状态的缩放确实能改变总敞口。如果不做此归一化，全市场统一的缩放系数会在敞口加权收益中抵消，只能通过换手影响成本。


# %% tags=[]
def _assign_base_weights(frame, n_quantiles):
    # 中文说明
    # 为每行计算多空权重，在其所属日期内按总敞口归一化。
    """Gross-normalized long-short weight for each row, normalized within its date."""
    raw_signal = np.select(
        [frame["quantile"] == n_quantiles, frame["quantile"] == 1], [1.0, -1.0], default=0.0
    )
    raw = pd.Series(raw_signal, index=frame.index)
    gross = raw.abs().groupby(frame[date_col]).transform("sum")
    return (raw / gross).where(gross > 0, 0.0)


# %% [markdown] tags=[]
# 组合收益为横截面各资产“权重 × 结果”的总和；换手为相邻日期之间各资产权重变化绝对值之和。


# %% tags=[]
def _compute_portfolio_returns(df, outcome_col, cost_bps):
    # 中文说明
    # 根据权重计算毛收益、换手、成本和净收益。
    """Compute gross return, turnover, cost, and net return from weights."""
    contribution = df["weight"] * df[outcome_col]
    portfolio_returns = contribution.groupby(df[date_col]).sum().reset_index(name="strategy_return")

    df_sorted = df.sort_values(["symbol", date_col]).copy()
    df_sorted["weight_change"] = (
        df_sorted.groupby("symbol")["weight"].diff().fillna(df_sorted["weight"]).abs()
    )
    turnover = df_sorted.groupby(date_col)["weight_change"].sum().reset_index(name="turnover")

    strategy_returns = portfolio_returns.merge(turnover, on=date_col, how="left")
    strategy_returns["turnover"] = strategy_returns["turnover"].fillna(0.0)
    cost_rate = cost_bps / 10_000
    strategy_returns["cost"] = strategy_returns["turnover"] * cost_rate
    strategy_returns["net_return"] = strategy_returns["strategy_return"] - strategy_returns["cost"]
    return strategy_returns


# %% [markdown] tags=[]
# 把五分位分组、权重归一化、市场状态缩放和换手成本合并为一个回测函数，训练期与测试期共用。


# %% tags=[]
def backtest_momentum_strategy(
    df: pd.DataFrame,
    regime_scaling: dict,
    n_quantiles: int = 5,
    cost_bps: float = 0,
    treatment_col: str = "skip_recent_6_1",
    outcome_col: str = "fwd_ret_21d",
) -> pd.DataFrame:
    # 中文说明
    # 以组合权重回测按市场状态缩放敞口的多空动量策略。
    """Backtest a regime-scaled long-short momentum strategy on portfolio weights."""
    df = df.copy()

    df["quantile"] = _assign_quintiles(df, treatment_col, n_quantiles)
    df["base_weight"] = _assign_base_weights(df, n_quantiles)

    df["weight"] = df["base_weight"]
    for regime, scale in regime_scaling.items():
        mask = df["regime_label"] == regime
        df.loc[mask, "weight"] = df.loc[mask, "base_weight"] * scale

    return _compute_portfolio_returns(df, outcome_col, cost_bps)


# %% [markdown] tags=[]
# <a id="5-out-of-sample-evaluation"></a>
#
# ## 5. 样本外评估
#
# 此前所有拟合均只使用训练期：市场状态阈值、CATE 估计和由此得到的缩放系数。现在固定这三项，首次将其用于测试期。

# %% tags=[]
print("\n" + "=" * 60)
print("OUT-OF-SAMPLE EVALUATION (HOLDOUT PERIOD)")
print("=" * 60)

test_pd = test_df.to_pandas()

# 测试期 IC，与训练期采用相同的逐日横截面定义
test_ic = cross_sectional_ic(test_pd)
# 显示文字：动量 IC（测试集）：`{test_ic:.4f}`
print(f"\nMomentum IC (test): {test_ic:.4f}")
# 显示文字：相对训练期的 IC 变化：`{test_ic - train_ic:+.4f}`
print(f"IC change from train: {test_ic - train_ic:+.4f}")

# 对留出数据运行回测
# 显示文字：正在对测试期运行回测……
print("\nRunning backtests on test period...")

naive_test = backtest_momentum_strategy(
    test_pd, NAIVE_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
causal_test = backtest_momentum_strategy(
    test_pd, CAUSAL_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
heuristic_test = backtest_momentum_strategy(
    test_pd, SIMPLE_HEURISTIC, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)


# %% [markdown] tags=[]
# 为各策略计算口径可比的风险和收益指标。


# %% tags=[]
def compute_metrics(returns: pd.Series, name: str) -> dict:
    # 中文说明
    # 相互重叠的 21 天前瞻收益的夏普比率。
    #
    # `returns` 每一行对应一个持仓日期及其未来 21 天收益。因此，相邻两行共享 20 天的底层损益。若对整列使用 `cumprod` 复利累乘，每天损益会被重复计算二十次；因此这里仅报告夏普比率（除去 sqrt(N_OVERLAP) 的 Newey–West 修正项，重叠不改变该比率；为表述清晰，此处略去这个修正）。
    """Sharpe ratio of overlapping 21-day forward returns.

    `returns` is one row per holding date with a 21-day forward return, so
    consecutive rows share 20 days of underlying P&L. Compounding the series
    via `cumprod` therefore double-counts each day twenty times; we report
    only the Sharpe ratio (invariant to overlap up to the sqrt(N_OVERLAP)
    Newey-West correction we omit here for clarity).
    """
    periods_per_year = 252 / FORWARD_DAYS
    ann_return = returns.mean() * periods_per_year
    ann_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0
    return {
        "name": name,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
    }


# %% tags=[]
# 显示文字：=== 留出期表现（扣除成本后）===
print("\n=== HOLDOUT PERIOD PERFORMANCE (After Costs) ===\n")

results = []
for name, strat_df in [
    ("Naive", naive_test),
    ("Causal", causal_test),
    ("Heuristic", heuristic_test),
]:
    metrics = compute_metrics(strat_df["net_return"], name)
    results.append(metrics)
    # 显示文字：`{name}` 策略：
    print(f"{name} Strategy:")
    # 显示文字：年化收益（均值 × 252／`{FORWARD_DAYS}`）：`{metrics['ann_return']:.2%}`
    print(f"  Ann. Return (mean × 252/{FORWARD_DAYS}): {metrics['ann_return']:.2%}")
    print(f"  Ann. Vol:                                {metrics['ann_vol']:.2%}")
    # 显示文字：夏普比率：`{metrics['sharpe']:.2f}`
    print(f"  Sharpe Ratio:                            {metrics['sharpe']:.2f}")
    print()

# %% [markdown] tags=[]
# <a id="in-sample-against-out-of-sample"></a>
#
# ### 样本内与样本外对照

# %% tags=[]
# 显示文字：=== 训练期表现（供比较）===
print("=== TRAINING PERIOD PERFORMANCE (For Comparison) ===\n")

naive_train = backtest_momentum_strategy(
    train_pd, NAIVE_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
causal_train = backtest_momentum_strategy(
    train_pd, CAUSAL_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
heuristic_train = backtest_momentum_strategy(
    train_pd, SIMPLE_HEURISTIC, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)

train_results = []
for name, strat_df in [
    ("Naive", naive_train),
    ("Causal", causal_train),
    ("Heuristic", heuristic_train),
]:
    metrics = compute_metrics(strat_df["net_return"], name)
    train_results.append(metrics)
    # 显示文字：`{name}`（训练期）：夏普比率 = `{metrics['sharpe']:.2f}`
    print(f"{name} (train): Sharpe = {metrics['sharpe']:.2f}")

print("\n=== IN-SAMPLE VS OUT-OF-SAMPLE COMPARISON ===\n")
print(f"{'Strategy':<12} {'Train Sharpe':>12} {'Test Sharpe':>12} {'Degradation':>12}")
print("-" * 50)
for train_m, test_m in zip(train_results, results, strict=False):
    degradation = test_m["sharpe"] - train_m["sharpe"]
    print(
        f"{train_m['name']:<12} {train_m['sharpe']:>12.2f} {test_m['sharpe']:>12.2f} {degradation:>+12.2f}"
    )

# %% [markdown] tags=[]
# <a id="sensitivity-to-the-transaction-cost-assumption"></a>
#
# ### 对交易成本假设的敏感性

# %% tags=[]
print("\n=== TRANSACTION COST SENSITIVITY (HOLDOUT PERIOD) ===\n")

COST_SCENARIOS = [5, 10, 15, 20]

sensitivity_results = []
for cost_bps in COST_SCENARIOS:
    naive_sens = backtest_momentum_strategy(
        test_pd, NAIVE_SCALING, N_QUANTILES, cost_bps, treatment_col, outcome_col
    )
    causal_sens = backtest_momentum_strategy(
        test_pd, CAUSAL_SCALING, N_QUANTILES, cost_bps, treatment_col, outcome_col
    )
    heuristic_sens = backtest_momentum_strategy(
        test_pd, SIMPLE_HEURISTIC, N_QUANTILES, cost_bps, treatment_col, outcome_col
    )

    for name, strat_df in [
        ("Naive", naive_sens),
        ("Causal", causal_sens),
        ("Heuristic", heuristic_sens),
    ]:
        metrics = compute_metrics(strat_df["net_return"], name)
        sensitivity_results.append(
            {"cost_bps": cost_bps, "strategy": name, "sharpe": metrics["sharpe"]}
        )

print(f"{'Cost (bps)':<12} {'Naive':>10} {'Causal':>10} {'Heuristic':>10}")
print("-" * 45)
for cost_bps in COST_SCENARIOS:
    row = {r["strategy"]: r["sharpe"] for r in sensitivity_results if r["cost_bps"] == cost_bps}
    print(f"{cost_bps:<12} {row['Naive']:>10.2f} {row['Causal']:>10.2f} {row['Heuristic']:>10.2f}")

# %% [markdown] tags=[]
# <a id="the-three-strategies-side-by-side"></a>
#
# ### 三种策略并列比较

# %% tags=[]
# 将各策略的收益合并到比较用数据框中
comparison = naive_test[[date_col, "net_return"]].rename(columns={"net_return": "naive"})
comparison = comparison.merge(
    causal_test[[date_col, "net_return"]].rename(columns={"net_return": "causal"}),
    on=date_col,
)
comparison = comparison.merge(
    heuristic_test[[date_col, "net_return"]].rename(columns={"net_return": "heuristic"}),
    on=date_col,
)
# 每一行都是与相邻记录重叠的 21 天前瞻收益，对全序列复利累乘会将每天损益重复计算二十次。按前瞻期限隔行抽取（每 21 行取一次）可得到不重叠序列，据此才能构建净值曲线。
non_overlap = comparison.iloc[::FORWARD_DAYS].copy()
for strat in ["naive", "causal", "heuristic"]:
    non_overlap[f"cum_{strat}"] = (1 + non_overlap[strat]).cumprod()

colors = {
    "naive": COLORS["blue"],
    "causal": COLORS["amber"],
    "heuristic": COLORS["copper"],
}

# %% tags=[]
# 用四幅图比较样本外表现
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Cumulative Returns",
        "Rolling 6-month Sharpe (126 rows of 21-day returns, annualized)",
        "Regime Scaling",
        "Drawdown",
    ),
)

for col, label in [
    ("cum_naive", "Naive"),
    ("cum_causal", "Causal"),
    ("cum_heuristic", "Heuristic"),
]:
    fig.add_trace(
        go.Scatter(
            x=non_overlap[date_col],
            y=non_overlap[col],
            name=label,
            line=dict(color=colors[col.replace("cum_", "")]),
        ),
        row=1,
        col=1,
    )


# %% tags=[]
for col, label in [("naive", "Naive"), ("causal", "Causal"), ("heuristic", "Heuristic")]:
    # 这里 126 行约等于 6 个月。每行是未来 21 天收益，因此其均值除以标准差是 21 天夏普比率，乘以 sqrt(252 / FORWARD_DAYS) 才得到年化值，与 `compute_metrics` 使用的系数相同。若乘 sqrt(252)，该子图的数值会比表中的口径大 sqrt(21) 倍。
    roll_sharpe = (
        comparison[col].rolling(126).mean()
        / comparison[col].rolling(126).std()
        * np.sqrt(252 / FORWARD_DAYS)
    )
    fig.add_trace(
        go.Scatter(
            x=comparison[date_col],
            y=roll_sharpe,
            name=label,
            line=dict(color=colors[col]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

regimes = ["low_vol", "mid_vol", "high_vol"]
for scaling, label, color in [
    (NAIVE_SCALING, "Naive", colors["naive"]),
    (CAUSAL_SCALING, "Causal", colors["causal"]),
    (SIMPLE_HEURISTIC, "Heuristic", colors["heuristic"]),
]:
    fig.add_trace(
        go.Bar(
            x=[f"{r} ({label})" for r in regimes],
            y=[scaling[r] for r in regimes],
            name=label,
            marker_color=color,
            showlegend=False,
        ),
        row=2,
        col=1,
    )


# %% tags=[]
for col, label in [("naive", "Naive"), ("causal", "Causal"), ("heuristic", "Heuristic")]:
    cum = (1 + non_overlap[col]).cumprod()
    fig.add_trace(
        go.Scatter(
            x=non_overlap[date_col],
            y=cum / cum.cummax() - 1,
            name=label,
            line=dict(color=colors[col]),
            showlegend=False,
        ),
        row=2,
        col=2,
    )

# 显示文字：三种按市场状态调节敞口规则的留出期表现
fig.update_layout(
    title="Holdout performance of the three regime-scaling rules",
    height=720,
    width=1100,
    barmode="group",
    margin=dict(t=80, b=80, l=70, r=50),
)
# 九个类别标签倾斜 -45 度，以默认刻度字号显示时过于拥挤。
fig.update_xaxes(tickfont=dict(size=9), row=2, col=1)
# 显示文字：四幅图比较朴素规则、因果规则和经验规则在留出期的表现。三个折线图中，每条线各代表一种规则。左上为从不重叠收益序列计算的累计净收益，右上为六个月滚动夏普比率，左下用分组柱状图显示低、中、高波动状态下各规则使用的缩放系数，右下展示各规则相对于自身历来峰值的回撤。三个折线图中各规则的轨迹均十分接近，累计收益曲线在留出期结束时均低于起点。
show_plotly_with_alt(
    fig,
    "Four panels comparing the naive, causal and heuristic regime-scaling rules over the "
    "holdout period, one line per rule in three of them. Top left plots cumulative net "
    "return from the non-overlapping series; top right plots a rolling six-month Sharpe "
    "ratio; bottom left is a grouped bar chart of the scaling factor each rule applies in "
    "the low, mid and high volatility regimes; bottom right plots drawdown from each rule's "
    "running peak. In all three line panels the rules track each other closely, and the "
    "cumulative curves end the holdout below where they started.",
)

# %% [markdown] tags=[]
# <a id="6-what-the-holdout-settles"></a>
#
# ## 6. 留出期能够检验什么？

# %% tags=[]
print("\n" + "=" * 60)
print("TRAIN AGAINST HOLDOUT")
print("=" * 60)

# 显示文字：动量 IC：训练期 `{train_ic:.4f}`，留出期 `{test_ic:.4f}`
print(f"\nMomentum IC: {train_ic:.4f} in training, {test_ic:.4f} in the holdout")

# %% [markdown] tags=[]
# <a id="reading-the-comparison"></a>
#
# ### 如何解读这项比较
#
# 上文的信息系数描述信号本身：逐日计算同一天横截面上动量与未来收益的秩相关，再对日期取均值。若训练期与留出期的 IC 变号，说明三项规则共同倚赖的关联并不稳定，评估任一规则时都应先注意这一点。但它本身不能决定策略赚了多少：策略交易的是五分位组合的收益差，并按状态调节敞口；平均秩相关翻转可对应多种不同的分组收益模式。下方三项夏普比率才描述各规则的实际表现。无论夏普比率还是 IC，都不能为用于缩放的因果估计本身提供证据。
#
# 因果分析所能确立的是训练期关于混杂的结论，且以控制变量充分为条件。它并非预测，留出期也不是检验这一因果估计的试验。即便正确估计了各状态内的效应，也仍可能赚不到收益，因为效应是否持续是另一个实证问题，原估计对此没有作承诺。
#
# 三项实践含义：
#
# - **与无需额外建模的基准比较。** `SIMPLE_HEURISTIC` 完全不用因果方法。因果规则相对它的表现差异才是采用复杂方法换来的结果；若没有差距，则在这个案例里没有取得额外收益。
# - **查看仓位规则的上下限。** 缩放系数限定在 `[MIN_SCALING_FLOOR, MAX_SCALING_CAP]` 内，并通过 `SHRINKAGE` 向中性收缩，因此噪声较大的 CATE 不会产生巨额仓位。这既限定损失，也限定潜在收益。
# - **改变成本假设，再判断结果。** 上方敏感性表格考察了不同的往返交易成本。若排名随成本假设改变，它说明的更可能是成本设定，而非策略本身的优劣。

# %% tags=[]
# 显示文字：各策略在留出期的夏普比率：
print("\nHoldout Sharpe by strategy:")
for r in results:
    print(f"  {r['name']:<12} {r['sharpe']:>6.2f}")
