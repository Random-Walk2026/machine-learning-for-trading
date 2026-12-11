# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="ols-and-the-inferential-toolkit"></a>
#
# # 普通最小二乘法与统计推断工具
#
# **第 11 章 | 第 11.1 节**
#
# **Docker 镜像**：`ml4t`
#
# 在转向预测框架之前，本篇先完整展示经典统计推断的做法。我们使用与第 11 章其余内容相同的 ETF 特征和标签，通过 statsmodels 拟合普通最小二乘（OLS）模型，依次考察系数显著性、高斯–马尔可夫假设的诊断，以及稳健标准误。
#
# **学习目标**
#
# - 阅读 statsmodels 的 OLS 回归摘要，解释系数、标准误、t 统计量和 p 值
# - 在面板数据上检验球形误差假设，考察异方差与残差自相关
# - 通过方差膨胀因子（VIF）识别多重共线性
# - 区分稳健标准误能解决与不能解决的问题
# - 理解为什么回归推断的诊断结果无法回答预测问题
#
# **书中对应内容**
#
# 第 11.1 节“从推断到预测”。下一本笔记本 `02_regularization_paths` 将转向以预测为目标的框架。
#
# **预备知识**
#
# - 熟悉线性回归及高斯–马尔可夫假设。
# - 理解异方差、自相关与方差膨胀因子（VIF）的基本概念。
# - ETF 案例的特征位于 `case_studies/etfs/features/financial.parquet`（第 8 章输出），标签位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`（第 7 章输出）。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# OLS 与统计推断工具：在转向预测之前检查经典推断的诊断结果。
"""OLS and the Inferential Toolkit - classical inference diagnostics before the prediction pivot."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
MAX_TRAIN_ROWS = 0
VIF_MAX_ROWS = 0

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="load-features-and-labels"></a>
#
# ## 载入特征与标签
#
# 本篇与第 11 章其余部分使用同一套 ETF 案例数据：第 8 章的金融特征，以及第 7 章的 21 日前瞻收益标签。

# %%
CASE_DIR = get_case_study_dir("etfs")

FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"
LABELS_PATH = CASE_DIR / "labels" / "fwd_ret_21d.parquet"

assert FEATURES_PATH.exists(), f"Features not found: {FEATURES_PATH}\nRun Ch8 ETF features first."
assert LABELS_PATH.exists(), f"Labels not found: {LABELS_PATH}\nRun Ch7 ETF labels first."

features_df = pl.read_parquet(FEATURES_PATH).with_columns(pl.col("timestamp").cast(pl.Date))
labels_df = pl.read_parquet(LABELS_PATH).with_columns(pl.col("timestamp").cast(pl.Date))

# %%
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"
LABEL_HORIZON_DAYS = 21  # TARGET_COL 中的前瞻窗口；它决定了以下各项重叠修正的长度

df = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner")

META_COLS = {"timestamp", ASSET_COL, TARGET_COL}
FEATURE_COLS = sorted(c for c in df.columns if c not in META_COLS)

# 删除全部为空值的特征（精简测试资产池中可能出现）
all_null = [c for c in FEATURE_COLS if df[c].null_count() == df.height]
if all_null:
    # 显示文字：删除 `{len(all_null)}` 个全空特征：`{all_null}`
    print(f"Dropping {len(all_null)} all-null features: {all_null}")
    df = df.drop(all_null)
    FEATURE_COLS = [c for c in FEATURE_COLS if c not in all_null]

# 将无穷值和 NaN 转为空值，再删除含空值的行
df = df.with_columns(
    [
        pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
        .then(None)
        .otherwise(pl.col(c))
        .alias(c)
        for c in FEATURE_COLS
    ]
)
df = df.drop_nulls(subset=FEATURE_COLS + [TARGET_COL]).sort(["timestamp", ASSET_COL])

# %% [markdown]
# 第 8 章用不同期限收益率之差构造 `skip_recent` 与 `mom_accel` 特征，因此 `skip_recent_12_1` 等于 `ret_252d - ret_21d`。若同时保留原始收益与这些差值，设计矩阵就会奇异，违反不存在完全多重共线性的假设，严重到下文的稳健协方差估计量根本无法计算。因此，先去掉五个组合特征。

# %%
REDUNDANT = {
    "mom_accel_short",
    "mom_accel_medium",
    "mom_accel_long",
    "skip_recent_6_1",
    "skip_recent_12_1",
}
n_redundant = len(REDUNDANT & set(FEATURE_COLS))
FEATURE_COLS = [c for c in FEATURE_COLS if c not in REDUNDANT]
if n_redundant:
    # 显示文字：已删除 `{n_redundant}` 个线性相关特征（由收益差构成的组合）
    print(f"Dropped {n_redundant} linearly dependent features (return-difference composites)")

if MAX_SYMBOLS > 0:
    assets = df[ASSET_COL].unique().sort().head(MAX_SYMBOLS).to_list()
    df = df.filter(pl.col(ASSET_COL).is_in(assets))

# 显示文字：数据形状：`{df.height:,}` 行 × `{len(FEATURE_COLS)}` 个特征
print(f"Shape: {df.height:,} rows x {len(FEATURE_COLS)} features")
# 显示文字：资产数：`{df[ASSET_COL].n_unique()}`
print(f"Assets: {df[ASSET_COL].n_unique()}")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown]
# <a id="what-is-in-the-panel"></a>
#
# ### 面板中有哪些数据
#
# 数据集有两个特点，决定了下面的诊断应如何计算，先加以考察。
#
# 第一是特征的来源。它们并非互不相关的测量，而是若干组对同一段价格历史使用不同窗口得到的指标，如多种期限的收益、多个窗口的波动率、移动平均线比率和振荡指标。同组指标走势相近，稍后的共线性诊断就会显示这一点。
#
# 第二是各 ETF 所包含的历史长度。这个面板并不平衡：2015 年上市的 ETF 不会有该年以前的数据，某行如有特征无法计算也会被删除。因此，一只标的的观测可能跳过另一些标的仍有记录的交易日。若仅按行顺序寻找“上一笔观测”，计算就可能悄悄跨过这些缺口。

# %%
FEATURE_FAMILY_PREFIXES = (
    "ret_",
    "vol_",
    "sharpe_",
    "sma_",
    "ema_",
    "rsi_",
    "bb_",
    "atr_",
    "natr_",
    "max_dd_",
    "volume_",
    "dollar_vol_",
)


def feature_family(name: str) -> str:
    # 中文说明
    # 按特征所依据的价格历史指标类型分组。
    """Group a feature under the price-history family it is computed from."""
    for prefix in FEATURE_FAMILY_PREFIXES:
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return "other"


family_counts = (
    pl.DataFrame({"feature": FEATURE_COLS})
    .with_columns(family=pl.col("feature").map_elements(feature_family, return_dtype=pl.String))
    .group_by("family")
    .agg(pl.len().alias("n_features"), pl.col("feature").sort().str.join(", ").alias("members"))
    .sort("n_features", descending=True)
)
family_counts

# %% [markdown]
# 图中显示各标的贡献的观测历史。每只 ETF 对应一行，只在该 ETF 实际出现的交易日画线。行内断开的部分，表示其他标的在这些交易日有观测，而该基金没有。
#
# **怎样读图。** 图形呈阶梯状：标的陆续进入面板，并非全部从样本起点开始；还有少数行在中间断开。这说明面板不平衡，继而带来两项影响。其一，合并拟合时，后期年份会获得更高权重，因为大多数数据行集中在那里。其二，按日期聚类的标准误在样本早期可用的横截面比后期窄得多，任何假定面板宽度固定的估计量都与图中事实相悖。

# %%
sessions_per_symbol = (
    df.group_by(ASSET_COL)
    .agg(
        pl.len().alias("sessions"),
        pl.col("timestamp").min().alias("first"),
        pl.col("timestamp").max().alias("last"),
    )
    .sort(["first", "sessions"])
)

fig, ax = plt.subplots(figsize=(9, 6))
for row, symbol in enumerate(sessions_per_symbol[ASSET_COL].to_list()):
    days = df.filter(pl.col(ASSET_COL) == symbol)["timestamp"].unique().sort().to_numpy()
    breaks = np.flatnonzero(np.diff(days).astype("timedelta64[D]").astype(int) > 5)
    for run in np.split(days, breaks + 1):
        ax.hlines(row, run[0], run[-1], linewidth=1.2)
ax.set_ylim(-1, sessions_per_symbol.height)
ax.set_yticks([])
# 显示文字：`{sessions_per_symbol.height}` 只 ETF，按首次出现的交易日排列
ax.set_ylabel(f"{sessions_per_symbol.height} ETFs, ordered by first session")
ax.set_xlabel("Session")
# 显示文字：样本期内各标的实际有报价的交易日
ax.set_title("Sessions each symbol quotes, across the sample")
ax.grid(axis="x", alpha=0.3)
# 显示文字：每只 ETF 一条横线，只覆盖它在面板中出现的交易日，按首次出现日排序。各线起点不同，少数线在中间断开。
show_with_alt(
    fig,
    "One horizontal line per ETF over the sessions it appears on, ordered by first "
    "session. Lines start at different dates and a few break in the middle.",
)

# 显示文字：面板中的交易日数：`{df['timestamp'].n_unique():,}`
print(f"Sessions in the panel: {df['timestamp'].n_unique():,}")
# 显示文字：每只标的的交易日数：最少 `{sessions_per_symbol['sessions'].min():,}`，中位数 `{int(sessions_per_symbol['sessions'].median()):,}`，最多 `{sessions_per_symbol['sessions'].max():,}`
print(
    "Sessions per symbol: "
    f"shortest {sessions_per_symbol['sessions'].min():,}, "
    f"median {int(sessions_per_symbol['sessions'].median()):,}, "
    f"longest {sessions_per_symbol['sessions'].max():,}"
)

# %% [markdown]
# <a id="select-a-single-training-fold"></a>
#
# ## 选取一个训练折
#
# 推断是样本内分析：在一个训练窗口拟合模型，考察其性质。这里取向前滚动验证的第一折，并留出验证集，以便在最后比较预测表现。

# %%
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

s = splits[0]
tr_start = np.datetime64(s["train_start"])
tr_end = np.datetime64(s["train_end"])
val_start = np.datetime64(s["val_start"])
val_end = np.datetime64(s["val_end"])

dates_np = df["timestamp"].to_numpy()
train_mask = (dates_np >= tr_start) & (dates_np <= tr_end)
val_mask = (dates_np >= val_start) & (dates_np <= val_end)

train_df = df.filter(train_mask)
X_train_raw = train_df.select(FEATURE_COLS).to_numpy()
y_train = train_df[TARGET_COL].to_numpy()
train_meta = train_df.select(["timestamp", ASSET_COL])
X_val_raw = df.filter(val_mask).select(FEATURE_COLS).to_numpy()
y_val = df.filter(val_mask)[TARGET_COL].to_numpy()

if MAX_TRAIN_ROWS > 0 and len(y_train) > MAX_TRAIN_ROWS:
    # 抽样要整只选入标的，不能随机抽单行：下文滞后 1 期和 21 期的诊断均从同一标的的时间序列读取数据，随机抽行会留下缺口。
    symbols_arr = train_meta[ASSET_COL].to_numpy()
    unique_symbols = np.unique(symbols_arr)
    rows_per_symbol = max(1, len(y_train) // len(unique_symbols))
    n_keep = max(1, min(len(unique_symbols), MAX_TRAIN_ROWS // rows_per_symbol))
    keep = np.random.default_rng(SEED).choice(unique_symbols, size=n_keep, replace=False)
    idx = np.flatnonzero(np.isin(symbols_arr, keep))
    X_train_raw = X_train_raw[idx]
    y_train = y_train[idx]
    train_meta = train_meta[idx]
    # 显示文字：为加快诊断，抽取 `{n_keep}` 只标的的完整序列（`{len(idx):,}` 行）
    print(f"Subsampled to {n_keep} whole symbols ({len(idx):,} rows) for faster diagnostics")

# 标准化特征（参数只用训练数据拟合）
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw)

# 在 statsmodels 输出中保留特征名称，避免使用难以解释的 x1/x2/…。
X_train_df = pd.DataFrame(X_train, columns=FEATURE_COLS)
X_val_df = pd.DataFrame(X_val, columns=FEATURE_COLS)
y_train_s = pd.Series(y_train, name=TARGET_COL)

# 显示文字：训练集：`{len(y_train):,}` 条观测（`{s['train_start']}` 至 `{s['train_end']}`）
print(f"Training: {len(y_train):,} observations ({s['train_start']} to {s['train_end']})")
# 显示文字：验证集：`{len(y_val):,}` 条观测（`{s['val_start']}` 至 `{s['val_end']}`）
print(f"Validation: {len(y_val):,} observations ({s['val_start']} to {s['val_end']})")

# %% [markdown]
# <a id="section-1-statsmodels-ols-summary"></a>
#
# ## 第 1 部分：statsmodels 的 OLS 回归摘要
#
# statsmodels 提供了 scikit-learn 省略的完整推断输出，包括系数标准误、t 统计量、p 值和模型层面的诊断。

# %%
X_train_c = sm.add_constant(X_train_df, has_constant="add")
ols_model = sm.OLS(y_train_s, X_train_c).fit()

# %%
print(ols_model.summary())

# %% [markdown]
# **阅读摘要**：系数表中，许多特征在 `P>|t|` 列的 p 值很小，看起来像是“显著”的预测变量。但模型整体的 $R^2$ 很低，这在横截面收益预测中很常见。样本很大时（数十万条观测），即使很小的效应也会在统计上“显著”，其经济量级却可能小到可以忽略。即使已剔除五个由精确线性组合得到的特征，其余特征之间仍普遍相关（VIF 将证实这一点），因此系数估计在不同样本间并不稳定。
#
# 尤其要注意，这些标准误以**球形误差**为前提，即误差方差恒定，且不同观测的误差互不相关。接下来将检验这一条件，同时考察不存在完全多重共线性的条件。

# %% [markdown]
# <a id="section-2-gauss-markov-diagnostic-battery"></a>
#
# ## 第 2 部分：高斯–马尔可夫假设的诊断
#
# 第 11.1 节列出四项高斯–马尔可夫假设：模型对参数呈线性、严格外生性、不存在完全多重共线性，以及球形误差。四项均成立时，OLS 是最佳线性无偏估计量（BLUE）。
#
# 原文称，四项假设中只有两项可以通过残差检验。球形误差包含两个条件：误差方差恒定（见下文的 Breusch–Pagan 检验），以及不同观测的误差互不相关（见下文的残差自相关诊断）。多重共线性则通过设计矩阵的 VIF 来考察。（译注：首句所说的“通过残差检验”与这里列出的诊断方法不完全一致。球形误差的诊断使用残差，多重共线性的诊断使用设计矩阵。）线性与外生性是关于数据生成过程的假设，残差无法证实这两项假设。即使模型设定有误，残差也可能表现良好。
#
# 我们还检验正态性。正态性**并非**高斯–马尔可夫假设。要使 t 和 F 统计量在有限样本中精确服从相应分布，需要正态性；OLS 具有 BLUE 性质则无须这一条件。

# %% [markdown]
# <a id="heteroscedasticity-breusch-pagan-test"></a>
#
# ### 异方差：Breusch–Pagan 检验
#
# 检验误差方差是否依赖于回归变量。金融收益具有时变波动率，即波动集聚，因此预期会拒绝同方差的零假设。

# %%
residuals = ols_model.resid
bp_stat, bp_pvalue, bp_fstat, bp_fpvalue = het_breuschpagan(residuals, X_train_c)

# 显示文字：Breusch–Pagan LM 统计量：`{bp_stat:.1f}`
print(f"Breusch-Pagan LM statistic: {bp_stat:.1f}")
print(f"p-value: {bp_pvalue:.2e}")
# 显示文字：F 统计量：`{bp_fstat:.1f}`（p = `{bp_fpvalue:.2e}`）
print(f"F-statistic: {bp_fstat:.1f} (p = {bp_fpvalue:.2e})")

if bp_pvalue < 0.05:
    # 显示文字：结果：拒绝同方差假设。
    print("\nResult: REJECT homoscedasticity.")
    # 显示文字：后果：通常的 OLS 标准误有偏，t 统计量和 p 值不可靠。
    print("Consequence: OLS standard errors are biased - t-stats and p-values are unreliable.")
else:
    # 显示文字：结果：在 5% 显著性水平上无法拒绝同方差假设。
    print("\nResult: Cannot reject homoscedasticity at 5% level.")

# %% [markdown]
# <a id="correlated-errors-residual-autocorrelation-within-each-asset"></a>
#
# ### 误差相关性：分别检验每只资产内部的残差自相关
#
# 这是一个面板：多个标的在同样的日期有观测。残差向量按日期排列，相邻项其实是*同一天的不同资产*，并非同一资产相邻两期的观测。若直接对该向量算 Durbin–Watson 或 Breusch–Godfrey 统计量，测到的会是横截面依赖，却被冠上序列相关之名。
#
# 为检验时间序列相关性，先按标的重组，将各自残差按时间排序，再分别衡量内部自相关。这里有三个有意义的滞后阶数。滞后 1 期检验昨日误差能否预测今日误差；滞后 5 期对应一个交易周；滞后 21 期等于标签期限。`fwd_ret_21d` 是 21 日前瞻收益，同一资产相邻两天的标签在 21 天的结果窗口中有 20 天重合。这种重叠从构造上就会产生延续至滞后 20 期的自相关，也是这里检测到的相关性的主要来源。到滞后 21 期时，结果窗口已不再重叠，剩下的才是数据自身具有的序列相关。
#
# 滞后必须按面板的交易日历计数，不能按行位置。如上面的非平衡历史所示，只要某一特征无法计算或 ETF 没有交易，该标的便会跳过对应交易日。在此训练窗口中，有三只标的间隔一年或更久才重新出现。如果按相邻行配对，这些横跨空档的观测也会被算进“滞后 1 期”。因此，先为每个残差写上所属交易日的编号，只有两个编号恰好相差所需期数时，才纳入该滞后的计算。Durbin–Watson 也采取相同原则，只使用连续两个交易日的观测对。

# %%
session_number = {
    day: number for number, day in enumerate(df["timestamp"].unique().sort().to_list())
}
resid_panel = train_meta.with_columns(
    residual=pl.Series(np.asarray(residuals)),
    session=pl.col("timestamp").replace_strict(session_number, return_dtype=pl.Int32),
).sort([ASSET_COL, "session"])


# %%
LAGS = (1, 5, 21)
MIN_PAIRS = 60  # 若有效观测对不足交易日数的四分之一，相关系数的参考价值很有限


# %%
def lagged_correlation(values: np.ndarray, sessions: np.ndarray, lag: int) -> float:
    # 中文说明
    # 计算恰好间隔 `lag` 个交易日的残差对之间的相关性，跳过缺口。
    """Correlate residual pairs exactly `lag` sessions apart, ignoring gaps."""
    on_grid = np.full(sessions[-1] - sessions[0] + 1, np.nan)
    on_grid[sessions - sessions[0]] = values
    earlier, later = on_grid[:-lag], on_grid[lag:]
    both = np.isfinite(earlier) & np.isfinite(later)
    if both.sum() < MIN_PAIRS:
        return float("nan")
    return float(np.corrcoef(earlier[both], later[both])[0, 1])


def gap_aware_durbin_watson(values: np.ndarray, sessions: np.ndarray) -> float:
    # 中文说明
    # 计算 Durbin–Watson 统计量，只计入连续交易日上的观测对。
    """Durbin-Watson counting only pairs on consecutive sessions."""
    consecutive = np.diff(sessions) == 1
    return float((np.diff(values)[consecutive] ** 2).sum() / (values**2).sum())


# %%
per_symbol = {lag: [] for lag in LAGS}
dw_per_symbol = []
for (_symbol,), group in resid_panel.group_by([ASSET_COL], maintain_order=True):
    r = group["residual"].to_numpy()
    sessions = group["session"].to_numpy()
    if len(r) < max(LAGS) + 2:
        continue
    dw_per_symbol.append(gap_aware_durbin_watson(r, sessions))
    for lag in LAGS:
        correlation = lagged_correlation(r, sessions, lag)
        if np.isfinite(correlation):
            per_symbol[lag].append(correlation)

autocorr_df = pl.DataFrame(
    {
        "lag": list(LAGS),
        "symbols_measured": [len(per_symbol[lag]) for lag in LAGS],
        "median_autocorr": [float(np.median(per_symbol[lag])) for lag in LAGS],
        "share_positive": [float(np.mean(np.array(per_symbol[lag]) > 0)) for lag in LAGS],
    }
)

# 显示文字：历史充分、可供检验的标的数：`{len(dw_per_symbol)}`
print(f"Symbols with enough history for the test: {len(dw_per_symbol)}")
# 显示文字：各标的内部 Durbin–Watson 统计量的中位数：`{float(np.median(dw_per_symbol)):.4f}`
print(f"Median within-symbol Durbin-Watson: {float(np.median(dw_per_symbol)):.4f}")
# 显示文字：（2.0 = 无自相关；<2 = 正自相关；>2 = 负自相关）
print("  (2.0 = no autocorrelation; <2 = positive; >2 = negative)")
autocorr_df

# %% [markdown]
# <a id="normality-jarque-bera-test"></a>
#
# ### 正态性：Jarque–Bera 检验
#
# 误差的正态性不属于四项高斯–马尔可夫假设，没有正态性 OLS 仍可具有 BLUE 性质。正态性保障的是 t 和 F 统计量在有限样本中严格服从相应的分布。当前样本很大，中心极限定理使系数估计近似正态；因此，本节各项诊断中，拒绝正态性的影响最小。
#
# 金融收益的尾部较厚，通常有正的超额峰度，因此检验几乎一定会拒绝正态性。

# %%
jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(residuals)

# 显示文字：Jarque–Bera 统计量：`{jb_stat:.1f}`
print(f"Jarque-Bera statistic: {jb_stat:.1f}")
print(f"p-value: {jb_pvalue:.2e}")
# 显示文字：偏度：`{skew:.3f}`（正态分布为 0）
print(f"Skewness: {skew:.3f} (normal = 0)")
# 显示文字：超额峰度：`{kurtosis:.3f}`（正态分布为 0）
print(f"Excess kurtosis: {kurtosis:.3f} (normal = 0)")

if jb_pvalue < 0.05:
    # 显示文字：结果：拒绝正态性。
    print("\nResult: REJECT normality.")
    # 显示文字：后果：有限样本下精确的 t 与 F 分布不再成立；但在当前
    print("Consequence: exact finite-sample t and F distributions do not hold; at this")
    # 显示文字：样本规模下，中心极限定理使正态近似足以使用。
    print("sample size the central limit theorem makes the normal approximation adequate.")
else:
    # 显示文字：结果：在 5% 显著性水平上无法拒绝正态性。
    print("\nResult: Cannot reject normality at 5% level.")

# %% [markdown]
# <a id="multicollinearity-variance-inflation-factors"></a>
#
# ### 多重共线性：方差膨胀因子
#
# VIF 衡量某个系数的方差因该特征与其他特征相关而膨胀多少。VIF > 5 是常见预警阈值，VIF > 10 表示严重多重共线性。不同期限的动量、不同口径的波动率等金融特征彼此广泛相关。

# %%
X_vif = X_train_c
if VIF_MAX_ROWS > 0 and len(X_vif) > VIF_MAX_ROWS:
    idx = np.random.default_rng(SEED).choice(len(X_vif), size=VIF_MAX_ROWS, replace=False)
    X_vif = X_vif.iloc[idx]
    # 显示文字：使用抽取的 `{VIF_MAX_ROWS:,}` 行计算 VIF
    print(f"VIF computed on {VIF_MAX_ROWS:,} sampled rows")

x_vif_values = X_vif.to_numpy()
vif_values = [variance_inflation_factor(x_vif_values, i) for i in range(1, x_vif_values.shape[1])]
vif_df = pl.DataFrame({"feature": FEATURE_COLS, "vif": vif_values}).sort("vif", descending=True)

n_high = vif_df.filter(pl.col("vif") > 10).height
n_moderate = vif_df.filter((pl.col("vif") > 5) & (pl.col("vif") <= 10)).height

# 显示文字：VIF > 10（严重）：`{n_high}` 个特征
print(f"VIF > 10 (severe): {n_high} features")
# 显示文字：VIF 为 5–10（中度）：`{n_moderate}` 个特征
print(f"VIF 5-10 (moderate): {n_moderate} features")
vif_df.head(15)

# %% [markdown]
# 较高的 VIF 证实了第 11.1 节的论述：金融特征普遍相关。5 日与 21 日动量、不同波动率指标以及量价指标都含有重叠信息。OLS 在相关特征间分配权重的结果具有任意性，因而不同样本中的系数估计可能不稳定，甚至会反转符号。

# %% [markdown]
# <a id="section-3-when-standard-errors-fail---robust-alternatives"></a>
#
# ## 第 3 部分：常规标准误失效时的稳健替代方案
#
# 稳健标准误只处理一种问题：误差不具球形性质。系数点估计不变，若线性和外生性成立，它们仍具有一致性；修正的只是在点估计周围衡量不确定性的方差估计。
#
# 对另两项设定问题，它无能为力。若模型遗漏相关变量或选错函数形式，外生性失效，系数估计本身便不一致。此时再稳健的标准误，也只是在更谨慎地描述一个错误的量。第 11.1 节直接指出：模型设定有误时，无偏保证失效，系数也失去作为结构参数的解释。换协方差估计量无法挽回这一点。

# %% [markdown]
# <a id="comparing-standard-error-estimates"></a>
#
# ### 比较不同标准误估计
#
# 下面每种估计量都会假定某些残差对互不相关。要问的是，上述诊断是否已经表明这些假设不成立。
#
# - **OLS**（默认）：任何两条不同观测的误差均不相关，所有观测的误差方差相同
# - **HC3**：仍假定任意两条观测的误差不相关，但允许方差随回归变量变化
# - **按日期聚类**：同一日期的任意两条观测可以相关，不同日期之间不得相关
# - **按日期和标的双向聚类**：额外允许同一标的的任意两条观测相关；若标的*和*日期均不同，仍假定相互独立
# - **Driscoll–Kraay**：在相邻日期组成的指定窗口内，整个横截面的观测都不必满足独立性假设
#
# 这个面板还存在一种其他方法没有兼顾、而最后一种方法允许的依赖。`fwd_ret_21d` 是 21 日前瞻收益，因此某标的在日期 *t* 的观测，与*另一只*标的在日期 *t+5* 的观测，共享十六天的结果窗口。这十六天影响市场的因素会同时留在两个残差里。双向聚类把这对观测当成独立的，Driscoll–Kraay 则不作这一假设。它先在每个日期内沿横截面汇总矩条件，再沿日期做 Newey–West 修正，既允许任意横截面相关，也允许指定滞后长度以内的序列相关。我们将滞后长度设为标签期限，因为由标签窗口造成的机械重叠到这里结束。
#
# 常规 HAC（Newey–West）是处理自相关的常用方案，但它是按一条时间序列的行顺序识别滞后的。对按日期排列的合并面板，这些所谓滞后实际跨越的是资产，并不能估计这里想要的时间序列相关性。只有将面板压缩至每个日期一条观测后，它才是恰当的工具；下文的 IC 计算正是这样处理。

# %%
ols_hc3 = sm.OLS(y_train_s, X_train_c).fit(cov_type="HC3")
date_groups = train_meta["timestamp"].to_physical().to_numpy()
symbol_groups = train_meta[ASSET_COL].cast(pl.Categorical).to_physical().to_numpy()
# Driscoll–Kraay 会在每个日期内求和，因此需要连续的期间编号，并要求行已按日期排序；载入时 `df` 已据此排序。
time_codes = np.unique(date_groups, return_inverse=True)[1]

ols_cluster_date = sm.OLS(y_train_s, X_train_c).fit(
    cov_type="cluster", cov_kwds={"groups": date_groups}
)
# 第二个聚类维度至少要有两个不同取值。精简运行（MAX_SYMBOLS=1 或 MAX_TRAIN_ROWS 过小）时可能不满足。
n_symbols_train = int(len(np.unique(symbol_groups)))
if n_symbols_train >= 2:
    ols_cluster_2way = sm.OLS(y_train_s, X_train_c).fit(
        cov_type="cluster", cov_kwds={"groups": np.column_stack([date_groups, symbol_groups])}
    )
    se_2way = ols_cluster_2way.bse[1:]
    n_sig_2way = int((np.abs(ols_cluster_2way.tvalues[1:]) > 1.96).sum())
else:
    se_2way = np.full(len(FEATURE_COLS), np.nan)
    n_sig_2way = None

ols_cluster = sm.OLS(y_train_s, X_train_c).fit(
    cov_type="nw-groupsum", cov_kwds={"time": time_codes, "maxlags": LABEL_HORIZON_DAYS}
)
# 显示文字：日期数：`{len(np.unique(date_groups)):,}`
print(f"Dates:  {len(np.unique(date_groups)):,}")
print(f"Symbols: {n_symbols_train:,}")
# 显示文字：Driscoll–Kraay 滞后期数：`{LABEL_HORIZON_DAYS}`（标签期限）
print(f"Driscoll-Kraay lags: {LABEL_HORIZON_DAYS} (the label horizon)")

# 比较各特征的标准误和 t 统计量（跳过索引 0 处的常数项）
se_comparison = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "coef": ols_model.params[1:],
        "se_ols": ols_model.bse[1:],
        "se_hc3": ols_hc3.bse[1:],
        "se_date": ols_cluster_date.bse[1:],
        "se_2way": se_2way,
        "se_cluster": ols_cluster.bse[1:],
        "t_ols": ols_model.tvalues[1:],
        "t_cluster": ols_cluster.tvalues[1:],
    }
).with_columns(
    se_ratio_cluster=pl.col("se_cluster") / pl.col("se_ols"),
)

# %% [markdown]
# 各估计量允许相关的观测对不同。在本例中，允许更多相关性会降低估计精度，表现为标准误扩大。图中比较各方法对所有特征算出的标准误与通常 OLS 标准误的比值。数值为 1 表示未发现需要修正的依赖；数值为 3 意味着通常 OLS 将该系数的精确程度夸大了三倍。

# %%
SE_ESTIMATORS = {
    "HC3": "se_hc3",
    "Clustered by date": "se_date",
    "Clustered by date + symbol": "se_2way",
    "Driscoll-Kraay": "se_cluster",
}

ratios, labels = [], []
for label, column in SE_ESTIMATORS.items():
    ratio = (se_comparison[column] / se_comparison["se_ols"]).to_numpy()
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size:
        ratios.append(ratio)
        labels.append(label)

fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot(ratios, vert=False, tick_labels=labels, widths=0.6)
ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
# 显示文字：标准误与通常 OLS 标准误之比
ax.set_xlabel("Standard error relative to the OLS standard error")
# 显示文字：不同估计方法的标准误相对于 OLS 的比值
ax.set_title("Standard errors by estimator, relative to OLS")
ax.grid(axis="x", alpha=0.3)
# 显示文字：箱线图中，每种估计方法一个箱体，显示其标准误除以 OLS 标准误的分布，以比值一处的虚线为参考。HC3 的箱体跨过虚线，另外三个则完全离开它。随着允许的依赖关系增多，各箱体逐渐右移且变宽；最下方最窄，最上方最宽。
show_with_alt(
    fig,
    "Box plots of each estimator's standard error divided by the OLS standard error, one box "
    "per estimator, against a dashed reference line at one. The HC3 box straddles that line; "
    "the other three sit clear of it, shifting further right and growing wider as the "
    "estimator admits more dependence, from the narrowest at the bottom to the widest at "
    "the top.",
)

# %% [markdown]
# 这里，允许更多相关性的估计量都给出更大的标准误，次序与它们允许的依赖类型一致。HC3 只允许不同观测的方差不等；按日期聚类进一步允许同日期的观测共同波动，这在此类面板中占了依赖关系的大部分；双向聚类及 Driscoll–Kraay 则再纳入同一标的跨时间的相关性。
#
# 这些做法都不会改变系数本身。改变的是已有证据能让你多大程度上相信它。

# %%
# 统计在 5% 显著性水平上判断发生变化的特征数
n_sig_ols = int((np.abs(ols_model.tvalues[1:]) > 1.96).sum())
n_sig_date = int((np.abs(ols_cluster_date.tvalues[1:]) > 1.96).sum())
n_sig_cluster = int((np.abs(ols_cluster.tvalues[1:]) > 1.96).sum())

# 显示文字：在 5% 水平上显著的特征数：
print("\nFeatures significant at 5% level:")
# 显示文字：OLS 标准误：`{n_sig_ols}` / `{len(FEATURE_COLS)}`
print(f"  OLS standard errors:         {n_sig_ols} / {len(FEATURE_COLS)}")
# 显示文字：按日期聚类：`{n_sig_date}` / `{len(FEATURE_COLS)}`
print(f"  Clustered by date:           {n_sig_date} / {len(FEATURE_COLS)}")
if n_sig_2way is not None:
    # 显示文字：按日期和标的双向聚类：`{n_sig_2way}` / `{len(FEATURE_COLS)}`
    print(f"  Clustered by date + symbol:  {n_sig_2way} / {len(FEATURE_COLS)}")
print(f"  Driscoll-Kraay:              {n_sig_cluster} / {len(FEATURE_COLS)}")
# 显示文字：差异：`{n_sig_ols - n_sig_cluster}` 个特征失去显著性
print(f"  Difference: {n_sig_ols - n_sig_cluster} features lose significance")

# %% [markdown]
# <a id="coefficients-with-panel-robust-confidence-intervals"></a>
#
# ### 系数与面板稳健置信区间
#
# 按系数绝对值给特征排序，并在每项估计周围绘制 Driscoll–Kraay 置信区间。区间宽度由下面的乘数 `CONF_Z` 决定；若误差线穿过零处虚线，就说明数据未能确定该系数的符号。

# %%
TOP_COEFS = 20
CONF_Z = 1.96  # 双侧 5% 显著性水平对应的标准正态临界值

coef_plot = (
    se_comparison.with_columns(abs_coef=pl.col("coef").abs())
    .sort("abs_coef", descending=True)
    .head(TOP_COEFS)
    .sort("coef")
)

y_pos = np.arange(coef_plot.height)
coef_values = coef_plot["coef"].to_numpy()
cluster_se = coef_plot["se_cluster"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 7))
ax.errorbar(
    x=coef_values,
    y=y_pos,
    xerr=CONF_Z * cluster_se,
    fmt="o",
    capsize=3,
    linewidth=1.5,
    markersize=4,
)
ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(coef_plot["feature"].to_list())
# 显示文字：系数估计（标准化特征，21 日前瞻收益）
ax.set_xlabel("Coefficient estimate (standardized feature, 21-day forward return)")
# 显示文字：系数估计及其 Driscoll–Kraay 置信区间
ax.set_title("Coefficient estimates with Driscoll-Kraay confidence intervals")
ax.grid(axis="x", alpha=0.3)
# 显示文字：图中画出最大的若干系数估计及其 Driscoll–Kraay 置信区间，按系数取值排序，竖虚线为零。多数置信区间跨越零线；没有跨越的多数位于排序两端，中间也有一两个。
show_with_alt(
    fig,
    "The largest coefficient estimates with Driscoll-Kraay confidence intervals, sorted by "
    "value, against a dashed vertical line at zero. Most of the intervals reach across the "
    "line. Those that do not are mostly at the two ends of the sort, with one or two in "
    "between.",
)

# %% [markdown]
# 将系数按大小排序并同时绘制区间，结论就清楚了。一旦估计量允许同日数据共同波动，又允许同一标的的误差随时间持续，绝对值最大的系数也多数无法与零区分。按系数大小排出的只是点估计，只有结合区间才能判断这一顺序是否有意义。


# %%
n_crosses_zero = int((np.abs(coef_values) <= CONF_Z * cluster_se).sum())
# 显示文字：在绝对值最大的 `{TOP_COEFS}` 个系数中，有 `{n_crosses_zero}` 个的 Driscoll–Kraay 置信区间包含零。
print(
    f"Of the {TOP_COEFS} largest coefficients, {n_crosses_zero} have a "
    f"Driscoll-Kraay interval that includes zero."
)

# %% [markdown]
# 稳健标准误通常比常规 OLS 标准误*大*，因而较少特征显得显著。这是合理的调整：通常的 OLS 忽略了误差中的相关结构，高估了精度。
#
# 计量经济学还提供了更具针对性的修正方法：
#
# - **WLS**（加权最小二乘法）：当方差函数已知或可估计时，显式建模异方差
# - **GLS/FGLS**（广义／可行广义最小二乘法）：通过变换模型同时处理异方差和自相关
# - **HAC（Newey–West）**：单一时间序列自相关的标准修正；将面板压缩为每个日期一个观测时即可使用，下一节计算 IC 时正是这种结构
# - **Fama–MacBeth**：在每个日期分别估计横截面回归，再用估计值构成的时间序列作推断，从而绕开同日依赖，无须显式建模
#
# 在注重统计建模的研究中，这些工具很有价值，但它们提高的是*推断*质量，不会直接改善*预测*。即使标准误估计正确，系数描述的仍是样本内关系，不能据此断言样本外预测能力。

# %% [markdown]
# <a id="section-4-why-this-doesnt-help-prediction"></a>
#
# ## 第 4 部分：为什么这些诊断无助于预测
#
# 现在计算对交易至关重要的指标：样本外信息系数（IC）。由于每个决策日都要对资产排序，我们在*每个日期内部*计算预测收益与实际收益之间的 Spearman 秩相关系数，得到当日的横截面 IC，再用验证期内的 IC 均值、信息比率 IR（$\bar{IC} / \sigma_{IC}$）以及 IC 时间序列的 t 统计量汇总结果。
#
# 这个 t 统计量的计算需要像第 2 部分的检验一样谨慎。每个日期的 IC 都以 21 日前瞻收益为依据，相邻两天的 IC 在 21 天的结果窗口中共享 20 天，因此该序列从构造上就有自相关。若将 IC 均值除以 $\sigma_{IC} / \sqrt{n}$，就等于假定各日期相互独立，所得显著性大约会被高估至原来的重叠程度平方根倍。这里报告经 HAC 修正的统计量，滞后期数设为标签期限，同时列出未经修正的统计量，以显示误差有多大。
#
# 计算均值前剔除了两个日期。其中一天，所有标的的预测值都相同，无法形成用于计算秩相关的排序，因此 Spearman 系数无定义，返回 NaN。另一天，有报价的标的太少，返回 null。两天都须剔除。在 Polars 中，null 与 NaN 是不同的值：删除 null 后仍会留下 NaN，而只要有一个 NaN，整个序列的均值就会是 NaN。

# %%
X_val_c = sm.add_constant(X_val_df, has_constant="add")
y_pred_val = np.asarray(ols_model.predict(X_val_c))

val_meta = df.filter(val_mask).select(["timestamp", ASSET_COL])
pred_df = val_meta.with_columns(prediction=pl.Series(y_pred_val))
ret_df = val_meta.with_columns(forward_return=pl.Series(y_val))

ic_per_date = cross_sectional_ic_series(
    pred_df,
    ret_df,
    pred_col="prediction",
    ret_col="forward_return",
    date_col="timestamp",
    entity_col=ASSET_COL,
)
# 按日期排序，因为 HAC 自协方差根据行顺序识别时间滞后。
ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic").sort("timestamp")
ic_mean = float(ic_clean["ic"].mean())
ic_std = float(ic_clean["ic"].std())
n_periods = ic_clean.height
ic_ir = ic_mean / ic_std if ic_std > 0 else float("nan")

ic_stats = compute_ic_hac_stats(ic_clean, ic_col="ic", label_horizon=LABEL_HORIZON_DAYS)

r2_train = ols_model.rsquared
r2_val = 1 - np.sum((y_val - y_pred_val) ** 2) / np.sum((y_val - y_val.mean()) ** 2)

print(f"In-sample R²:            {r2_train:.4f}")
print(f"Out-of-sample R²:        {r2_val:.4f}")
# 显示文字：样本外 IC 均值：`{ic_mean:.4f}`
print(f"Out-of-sample IC mean:   {ic_mean:.4f}")
# 显示文字：样本外 IC 的信息比率：`{ic_ir:.2f}`
print(f"Out-of-sample IC IR:     {ic_ir:.2f}")
# 显示文字：经 HAC 修正的 IC t 统计量：`{ic_stats['t_stat']:.2f}`（p = `{ic_stats['p_value']:.3f}`，
print(f"IC t-stat, HAC:          {ic_stats['t_stat']:.2f}  (p = {ic_stats['p_value']:.3f},")
# 显示文字：滞后 `{ic_stats['effective_lags']}` 期，日期数 n=`{n_periods}`）
print(f"                          {ic_stats['effective_lags']} lags, n={n_periods} dates)")
# 显示文字：未经修正的 IC t 统计量：`{ic_stats['naive_t_stat']:.2f}`（将各日期当作独立观测）
print(f"IC t-stat, naive:        {ic_stats['naive_t_stat']:.2f}  (treats dates as independent)")
# 显示文字：显著特征数：`{n_sig_cluster}`（Driscoll–Kraay）
print(f"Significant features:    {n_sig_cluster} (Driscoll-Kraay)")

# %% [markdown]
# <a id="validation-predictions-and-residuals"></a>
#
# ### 验证集上的预测与残差
#
# 左图比较预测收益与实际收益，右图显示预测值与残差的关系。验证集较大时采用抽样，以便看清图形。

# %%
MAX_PLOT_POINTS = 20000
if len(y_val) > MAX_PLOT_POINTS:
    idx = np.random.default_rng(SEED).choice(len(y_val), size=MAX_PLOT_POINTS, replace=False)
    y_val_plot = y_val[idx]
    y_pred_plot = y_pred_val[idx]
else:
    y_val_plot = y_val
    y_pred_plot = y_pred_val

residuals_plot = y_val_plot - y_pred_plot

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].scatter(y_pred_plot, y_val_plot, s=8, alpha=0.25, edgecolor="none")
diag_min = min(y_pred_plot.min(), y_val_plot.min())
diag_max = max(y_pred_plot.max(), y_val_plot.max())
axes[0].plot([diag_min, diag_max], [diag_min, diag_max], linestyle="--", linewidth=1.2)
# 显示文字：预测收益
axes[0].set_xlabel("Predicted Return")
# 显示文字：实际收益
axes[0].set_ylabel("Realized Return")
# 显示文字：实际收益与预测收益
axes[0].set_title("Realized against predicted return")
axes[0].grid(alpha=0.3)

axes[1].scatter(y_pred_plot, residuals_plot, s=8, alpha=0.25, edgecolor="none")
axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
axes[1].set_xlabel("Predicted Return")
# 显示文字：残差（实际值 − 预测值）
axes[1].set_ylabel("Residual (Realized - Predicted)")
# 显示文字：残差与预测收益
axes[1].set_title("Residual against predicted return")
axes[1].grid(alpha=0.3)

# 显示文字：验证集上的两幅散点图：一幅对照实际与预测收益，以 45 度线为参照；另一幅对照残差与预测收益。
show_with_alt(
    fig,
    "Two scatter plots over the validation set: realized against predicted return "
    "with a 45-degree reference line, and residual against predicted return.",
)

# %% [markdown]
# <a id="why-out-of-sample-r2-can-go-negative"></a>
#
# ### 为什么样本外 $R^2$ 可能为负
#
# 样本内外的 $R^2$ 使用同一个公式：
#
# $$R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
#       = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$
#
# 分母 $SS_{\text{tot}}$ 衡量围绕均值的总变异，分子 $SS_{\text{res}}$ 衡量使用模型预测后剩余的残差变异。当 $R^2 = 0$ 时，模型的表现与对每个观测都预测 $\bar{y}$ 相当。
#
# **在样本内**，含截距的 OLS 保证 $R^2 \geq 0$。截距保证预测均值等于观测均值（$\bar{\hat{y}} = \bar{y}$），因此模型至少可以做到与预测常数均值的基准一样好。按构造，拟合系数会使 $SS_{\text{res}}$ 最小。
#
# **在样本外**，上述两项保证都不再成立。第一，系数是针对训练集优化的，并非针对验证集。它们可能放大噪声，未能捕捉信号，导致 $SS_{\text{res}} > SS_{\text{tot}}$，使 $R^2$ 低于零。第二，截距校准的是训练期的平均收益。验证期若有不同的均值（非平稳金融数据中很常见），预测值便会系统性地偏移到错误水平。即便模型的收益排名正确，这种水平误差仍会推高 $SS_{\text{res}}$。
#
# 上面打印的样本外 $R^2$ 同时体现了这两个影响。以零为参照：结果低于零，表示拟合的系数和训练期截距合在一起，预测还不如简单地对所有观测都取验证期自身的平均收益。
#
# IC 回答另一个问题，两者的判断可能不同。IC 是 Spearman 秩相关，对水平平移或正比例缩放不敏感；即使预测收益的幅度校准很差，模型仍可能排对顺序。这解释了为何量化金融通常用 IC 而非 $R^2$ 来衡量横截面收益预测。还应结合 HAC 的 p 值来读 IC，不能只看符号：这里仅涉及一个案例的一个验证折，旁边未经修正的统计量将重叠窗口当成独立观测，夸大了证据力度。
#
# 上述诊断——Breusch–Pagan、残差自相关、Jarque–Bera 和 VIF——都不衡量样本外排名准确性。系数可能在统计上显著，却对预测毫无贡献（样本很大、效应很小），反过来也可能成立。诊断告诉我们对参数值的*推断*是否可靠；能否据此得到有用的*预测*，则需另行检验。
#
# 这是第 11.1 节的核心认识：推断工具与预测工具回答的问题不同。算法交易关心的是“模型能否准确地对未来收益排序？”回答它要靠样本外评估，不能靠假设检验。
#
# 第 11.2 节将引入正则化，通过以偏差换取较小的方差，直接针对预测质量。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **statsmodels 提供完整的统计推断工具**：标准误、t 统计量、p 值、F 检验，以及一系列 scikit-learn 有意省略的诊断检验。
#
# 2. **ETF 面板在两个方面都违反了球形误差假设**：误差方差依赖回归变量（Breusch–Pagan 检验拒绝同方差），且同一资产的残差存在自相关，主要因为 21 日前瞻标签使相邻观测的结果窗口重叠。特征间也普遍共线（许多特征 VIF > 10）。
#
# 3. **面板统计量实际测到什么，取决于数据行按什么顺序排列。** 对按日期排列的面板直接算 Durbin–Watson，会将横截面依赖误报为序列相关；同一顺序也会使 Newey–West 算的是跨资产滞后，而非跨时间滞后。应先按资产重组，仅在诊断未发现依赖的位置容许估计量假定独立，并注明报告结果用的是哪一种估计量。本例中，重叠标签使不同标的*和*相邻日期之间的残差相关，只按任一维度聚类都不够，因此采用 Driscoll–Kraay。
#
# 4. **稳健标准误只能修复一种问题。** 误差不具球形性质时，它修正的是方差估计。如果外生性不成立或函数形式错误，点估计本身便不一致，稳健标准误既无法挽救这样的模型，也不会使预测更准确。
#
# 5. **预测需要另一套做法**：将正则化与样本外评估结合起来。下一本笔记本介绍岭回归、LASSO 和弹性网络。
#
# **下一篇**：`02_regularization_paths` 通过正则化回归和向前滚动交叉验证，
# 介绍以预测为目标的框架。
