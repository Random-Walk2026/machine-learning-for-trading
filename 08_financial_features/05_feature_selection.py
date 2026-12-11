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
# <a id="feature-selection-and-deduplication"></a>
#
# # 特征筛选与去重
#
# **第 8 章：特征工程**
# **对应小节**：8.6，组合特征与控制搜索范围
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 特征工程会产生大量候选，包括不同回看窗口、各种变换及交互项。本笔记本演示如何通过系统筛选与去重，将其缩减为一组目标明确、可供生产使用的特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 计算横截面信息系数（IC），按预测能力为特征排名。
# 2. 用相关性筛选去掉冗余特征。
# 3. 对近似重复的特征聚类并选择代表项。
# 4. 使用 Benjamini–Hochberg 错误发现率（FDR）控制多重检验带来的误发现。
# 5. 通过自助抽样的 IC 评估特征稳定性。
# 6. 比较按 IC 与按机器学习模型（LightGBM）得到的重要性排名。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 运行 [`03_financial_features`](../case_studies/etfs/03_financial_features.ipynb) 以生成 `financial.parquet`。
# - 需要 `ml4t-diagnostic` 和 `ml4t-engineer` 库。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Harvey、Liu 与 Zhu（2016），讨论因子研究中的多重检验。
# - Meinshausen 与 Bühlmann（2010），讨论稳定性选择。
#
# **输出**：供第 9 章使用的已选特征列表。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 环境设置

# %% tags=[]
# 中文说明
# 特征筛选与去重：把候选特征缩减为一组面向生产的特征。
"""Feature Selection and Deduplication: reduce feature candidates to a focused production set."""

import warnings
from datetime import date

# 在 scikit-learn 之前导入，使 LightGBM 的 OpenMP 运行时先加载。如果等到下方计算模型重要性才导入，就来不及确定其加载顺序。
import lightgbm  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import statsmodels.api as sm
import yaml
from ml4t.diagnostic.metrics import pooled_ic
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

# 置换重要性使用没有列名的数组预测，而 LightGBM 始终记录特征名，导致每次预测都触发警告。这里仅按消息内容筛去该警告，其余 sklearn 警告仍保留。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)

from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
START_DATE = "2006-01-01"
N_BOOTSTRAP = 50
MAX_SYMBOLS = 0
SEED = 42
# 下方各步骤使用的阈值集中在此声明，确保图、打印表与文字使用同一个数。
CORR_THRESHOLD = 0.9  # 两项特征的 |r| 超过此值即视为冗余。
IC_THRESHOLD = 0.01  # |IC| 低于此值则认为该特征缺少预测优势。
FDR_ALPHA = 0.05  # Benjamini–Hochberg 错误发现率。
BOOTSTRAP_SAMPLE_FRAC = 0.8  # 每份自助样本有放回抽取的行数。
STABILITY_MIN_SIGN_CONSISTENCY_PCT = 80.0  # 自助样本中 IC 保持同一符号的比例。

# %% tags=[]
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-from-etf-case-study"></a>
#
# ## 从 ETF 案例载入特征
#
# ETF 案例的特征已存入 `case_studies/etfs/features/`。

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"

if not FEATURES_PATH.exists():
    raise FileNotFoundError(
        f"Features file not found at {FEATURES_PATH}. "
        "Please run case_studies/etfs/03_financial_features.py first."
    )

features_df = pl.read_parquet(FEATURES_PATH)
prices_df = load_etfs()

# %% [markdown] tags=[]
# 特征选择是在开发阶段作出的决策，因此不能使用留出集数据。留出集的起始日期取自该案例自身的 `setup.yaml` 文件中的 `evaluation.holdout_start` 配置项，所遵循的规则见 `06_strategy_definition/02_cv_foundations`。下文的 IC 排名、多重检验校正、稳定性选择和模型重要性计算都只读取留出集起始日期之前的数据行。未来收益率标签也使用已按此边界筛选的价格计算，因此每个标签的计算都只涉及边界之前的价格。

# %% tags=[]
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])

# 按日期筛选，只使用开发窗口 [START_DATE, HOLDOUT_START)。
features_df = features_df.filter(
    (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") < HOLDOUT_START)
)
prices_df = prices_df.filter(
    (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") < HOLDOUT_START)
)

if MAX_SYMBOLS > 0:
    top_symbols = (
        features_df.group_by("symbol")
        .len()
        .sort("len", descending=True)
        .head(MAX_SYMBOLS)["symbol"]
    )
    features_df = features_df.filter(pl.col("symbol").is_in(top_symbols))
    prices_df = prices_df.filter(pl.col("symbol").is_in(top_symbols))

# 按需计算未来收益率。
labels_df = (
    prices_df.sort(["symbol", "timestamp"])
    .with_columns(
        (pl.col("close").shift(-21).over("symbol") / pl.col("close") - 1).alias("fwd_return_1m")
    )
    .select(["timestamp", "symbol", "fwd_return_1m"])
    .drop_nulls()
)

# 显示文字：特征：`{features_df.shape}`
print(f"Features: {features_df.shape}")
print(f"Labels: {labels_df.shape}")
# 显示文字：开发窗口：`{START_DATE}` 至 `{HOLDOUT_START}`；此处不读取留出集
print(f"Development window: {START_DATE} to {HOLDOUT_START}; the holdout is not read here")

# %% tags=[]
all_feature_cols = [c for c in features_df.columns if c not in ["timestamp", "symbol"]]

# %% [markdown] tags=[]
# 把非有限特征值转换为空值，例如短窗口夏普比率可能出现的 0/0。若保留成 NaN，它会通过只删除空值的 `drop_nulls`，再经 `pl.corr` 扩散到面板相关矩阵中，既扭曲这些特征的相关系数，也会导致聚类时错误分组。

# %% tags=[]
features_df = features_df.with_columns(
    [
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
        for c in all_feature_cols
    ]
)

# 显示文字：可用特征数：`{len(all_feature_cols)}`
print(f"Available features: {len(all_feature_cols)}")
for i, col in enumerate(all_feature_cols, 1):
    print(f"  {i:2d}. {col}")

# %% [markdown] tags=[]
# <a id="compute-information-coefficient-ic"></a>
#
# ## 计算信息系数（IC）
#
# 这里的 IC 是特征与未来收益率之间的 Spearman 秩相关。我们计算**横截面** IC，按日求相关再取平均；将所有日期合并的 IC 会混杂时间序列漂移与真正的横截面预测能力。

# %% tags=[]
# 将特征与未来收益率合并。
analysis = features_df.join(
    labels_df.select(["timestamp", "symbol", "fwd_return_1m"]),
    on=["timestamp", "symbol"],
    how="inner",
).drop_nulls(subset=["fwd_return_1m"])

# 显示文字：分析数据集：`{analysis.shape}`
print(f"Analysis dataset: {analysis.shape}")

# %% [markdown] tags=[]
# 对每个日期分别计算横截面 IC，再按时间戳排序。排序不能省略：`group_by` 不保证保留顺序，而下方的 Newey–West t 统计量需要将各特征的日 IC 序列对常数项回归并进行自协方差校正，只有序列按时间排列才有意义。

# %% tags=[]
ic_by_date = (
    analysis.group_by("timestamp")
    .agg([pl.corr(col, "fwd_return_1m", method="spearman").alias(col) for col in all_feature_cols])
    .sort("timestamp")
)

# %% [markdown] tags=[]
# 由于信息集重叠、共同因子变化较慢，日度 IC 会存在时间自相关。下方单元同时报告假设独立同分布时的 t 统计量，以及将 IC 序列对常数项回归后算出的 Newey–West t 统计量。后续多重检验校正使用后者。
#
# 当某一天一个特征对所有证券都为常数时，`pl.corr` 返回浮点 NaN，而非空值，所以应按数值是否有限来筛选每日 IC。若某特征的大多数日期都无法定义横截面 IC，或有定义的 IC 没有任何方差，说明它只是随日期变化的序列，没有可用的横截面信号。这样的特征要从排名及所有后续步骤中剔除。

# %% tags=[]
NW_MAXLAGS = 12
MIN_IC_OBS = 20
MIN_DEFINED_FRAC = 0.5


def finite_daily_ics(col: str) -> np.ndarray | None:
    # 中文说明
    # 返回特征中有限的逐日横截面 IC；若没有可用的横截面变异，返回 ``None``。
    """Finite daily cross-sectional ICs for a feature, or ``None`` when it has
    no usable cross-sectional variation."""
    ics = ic_by_date[col].to_numpy()
    ics = ics[np.isfinite(ics)]
    if len(ics) < MIN_IC_OBS or len(ics) / ic_by_date.height < MIN_DEFINED_FRAC:
        return None
    if np.std(ics, ddof=1) == 0:
        return None
    return ics


ic_results = {}
excluded_features = []
for col in all_feature_cols:
    daily_ics = finite_daily_ics(col)
    if daily_ics is None:
        excluded_features.append(col)
        continue

    mean_ic = np.mean(daily_ics)
    std_ic = np.std(daily_ics, ddof=1)
    t_stat_iid = mean_ic / (std_ic / np.sqrt(len(daily_ics)))
    nw = sm.OLS(daily_ics, np.ones(len(daily_ics))).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_MAXLAGS}
    )
    ic_results[col] = {
        "ic": mean_ic,
        "ic_std": std_ic,
        "t_stat_iid": t_stat_iid,
        "t_stat_NW": float(nw.tvalues[0]),
        "n": len(daily_ics),
    }

ic_df = (
    pl.DataFrame(
        [
            {
                "feature": k,
                "ic": v["ic"],
                "t_stat_iid": v.get("t_stat_iid"),
                "t_stat_NW": v.get("t_stat_NW"),
                "n_obs": v["n"],
            }
            for k, v in ic_results.items()
        ]
    )
    .with_columns(pl.col("ic").abs().alias("ic_abs"))
    .sort("ic_abs", descending=True)
)

if excluded_features:
    # 显示文字：已排除 `{len(excluded_features)}` 个没有横截面变化的特征（只随日期变化的序列）：`{excluded_features}`
    print(
        f"Excluded {len(excluded_features)} features with no cross-sectional "
        f"variation (date-level series): {excluded_features}"
    )
# 显示文字：特征 IC 排名（前 15），Newey–West 滞后 `{NW_MAXLAGS}` 期：
print(f"\nFeature IC Rankings (top 15), Newey-West with {NW_MAXLAGS} lags:")
ic_df.head(15)

# %% tags=[]
# IC 柱状图。
fig, ax = plt.subplots(figsize=(10, 8))
ic_pd = ic_df.to_pandas().sort_values("ic_abs", ascending=True)
colors = [COLORS["positive"] if ic > 0 else COLORS["negative"] for ic in ic_pd["ic"]]
ax.barh(ic_pd["feature"], ic_pd["ic"], color=colors)
ax.axvline(0, color="black", linewidth=0.5)
# 在筛选实际应用的相同 |IC| 阈值处画参考线。筛选能留下的特征须位于参考线上或之外，使图与代码口径一致。
# 显示文字：IC 阈值（`{IC_THRESHOLD}`）
ax.axvline(
    IC_THRESHOLD, color="orange", linestyle="--", alpha=0.7, label=f"IC threshold ({IC_THRESHOLD})"
)
ax.axvline(-IC_THRESHOLD, color="orange", linestyle="--", alpha=0.7)
# 显示文字：信息系数（Spearman）
ax.set_xlabel("Information Coefficient (Spearman)")
# 显示文字：特征 IC 排名
ax.set_title("Feature IC Ranking")
ax.legend()
# 显示文字：水平柱按横截面 IC 的绝对值排列候选特征，特征名称列在左侧。无论正负，绝对值最大者在最上，接近零者在底部。正值从零值实线向右延伸，以绿色表示，负值向左，以红色表示。橙色竖虚线在零点两侧标示 IC 阈值，并有图例。最长绿柱属于距五十二周低点的距离，其后是归一化真实波幅及一组波动率指标。两项动量加速度特征的红柱最长，因其较大负 IC 而排名靠前。下半部特征的柱位于两条虚线之间，表示 |IC| 小于阈值。
show_with_alt(
    fig,
    (
        "A horizontal bar chart ranking the candidate features by the size of their "
        "cross-sectional information coefficient, ordered by absolute value so the "
        "strongest sit at the top whichever way they point and the near-zero ones at the "
        "bottom, with feature names down the left edge. Bar direction carries the sign: "
        "bars "
        "extending right from a solid zero line are green and those extending left are "
        "red. Two dashed orange vertical lines mark the IC threshold either side of "
        "zero, and a legend names them. The longest green bar belongs to the distance "
        "from the fifty-two week low, followed by a normalised true range and a group "
        "of volatility measures. Two momentum acceleration features carry the longest "
        "red bars and sit high in the ordering because their coefficients are large and "
        "negative. Bars in the lower half fall inside the dashed lines, so those "
        "candidates carry an IC smaller than the threshold in absolute terms."
    ),
)

# %% [markdown] tags=[]
# <a id="correlation-filtering"></a>
#
# ## 相关性筛选
#
# 高度相关的特征包含重叠信息。先在完整面板（所有开发期日期与证券）上计算两两相关系数。若绝对相关系数超过 `CORR_THRESHOLD`，从每对冗余特征中保留 IC 更强者。阈值在参数单元声明，输出标题显示实际设定值。

# %% tags=[]
feature_matrix = features_df.select(all_feature_cols).drop_nulls()
corr_np = feature_matrix.corr().to_numpy()

# 显示文字：相关矩阵：`{corr_np.shape[0]}` × `{corr_np.shape[1]}` 个特征
print(f"Correlation matrix: {corr_np.shape[0]} × {corr_np.shape[1]} features")


# %% [markdown] tags=[]
# <a id="remove-redundant-features"></a>
#
# ### 移除冗余特征
#
# 使用贪心方法，从每对高度相关的特征中剔除较弱的一项。


# %% tags=[]
def filter_correlated_features(
    corr_matrix: np.ndarray,
    feature_names: list[str],
    ic_scores: dict[str, float] | None = None,
    threshold: float = CORR_THRESHOLD,
) -> tuple[list[str], list[str]]:
    # 中文说明
    # 删除高度相关的特征，每对保留 IC 较强的一项。
    """Remove highly correlated features, keeping the one with higher IC."""
    removed = set()
    n = len(feature_names)

    for i in range(n):
        if feature_names[i] in removed:
            continue
        for j in range(i + 1, n):
            if feature_names[j] in removed:
                continue
            if abs(corr_matrix[i, j]) > threshold:
                if ic_scores:
                    ic_i = abs(ic_scores.get(feature_names[i], 0))
                    ic_j = abs(ic_scores.get(feature_names[j], 0))
                    to_remove = feature_names[j] if ic_i >= ic_j else feature_names[i]
                else:
                    to_remove = feature_names[j]
                removed.add(to_remove)

    kept = [f for f in feature_names if f not in removed]
    return kept, list(removed)


# %% tags=[]
ic_scores = {row["feature"]: row["ic"] for row in ic_df.to_dicts()}

kept_after_corr, removed_by_corr = filter_correlated_features(
    corr_matrix=corr_np,
    feature_names=all_feature_cols,
    ic_scores=ic_scores,
    threshold=CORR_THRESHOLD,
)

# 显示文字：相关性筛选（阈值=`{CORR_THRESHOLD}`）：
print(f"Correlation Filtering (threshold={CORR_THRESHOLD}):")
# 显示文字：筛选前：`{len(all_feature_cols)}` 个特征
print(f"  Before: {len(all_feature_cols)} features")
# 显示文字：筛选后：`{len(kept_after_corr)}` 个特征
print(f"  After:  {len(kept_after_corr)} features")
print(f"  Removed: {removed_by_corr}")

# %% [markdown] tags=[]
# <a id="clustering-and-deduplication"></a>
#
# ## 聚类与去重
#
# 去除超过该阈值的特征对后，仍可能剩下许多近似重复项。层次聚类将相似特征分组，每组选择一个代表，既保留不同特征族间的差异，又减少族内冗余。
#
# **连接方法的选择**：这里使用**完全连接**。Ward 方法假定欧几里得距离，而基于相关性的距离并不满足此条件。本面板中许多特征有中等相关，平均连接可能使特征形成长链；完全连接可避免这一现象，形成成员彼此近似重复的紧凑簇。

# %% [markdown] tags=[]
# 只对可计算横截面 IC 的特征聚类。先前剔除的日期级序列缺乏可供分组的横截面相关结构。

# %% tags=[]
cluster_features = [f for f in kept_after_corr if f in ic_scores]

# 为要聚类的特征构建相关矩阵。
surv_idx = [all_feature_cols.index(f) for f in cluster_features]
surv_corr = corr_np[np.ix_(surv_idx, surv_idx)]

# Distance = 1 - |ρ| (NaN correlations treated as uncorrelated → distance 1.0)
dist_matrix = 1 - np.abs(np.nan_to_num(surv_corr, nan=0.0))
np.fill_diagonal(dist_matrix, 0)
dist_matrix = (dist_matrix + dist_matrix.T) / 2
dist_matrix = np.clip(dist_matrix, 0, 2)

dist_condensed = squareform(dist_matrix, checks=False)
link = linkage(dist_condensed, method="complete")

# %% tags=[]
# 按聚类排序的热图。
leaves = leaves_list(link)
reordered_names = [cluster_features[i] for i in leaves]
reordered_corr = surv_corr[np.ix_(leaves, leaves)]

fig, ax = plt.subplots(figsize=(14, 12))
n_feats = len(reordered_names)
sns.heatmap(
    reordered_corr,
    annot=(n_feats <= 25),
    fmt=".2f",
    annot_kws={"size": 6},
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
    xticklabels=reordered_names,
    yticklabels=reordered_names,
    cbar_kws={"label": "Correlation"},
)
# 显示文字：特征相关性（按完全连接聚类排序）
ax.set_title("Feature Correlation (Clustered, Complete Linkage)")
ax.tick_params(axis="both", labelsize=8)
plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
# 显示文字：大型方阵热图按相同聚类顺序排布行列。主对角线为各特征与自身的相关，呈深红。色条从负一的深蓝、零的白色到正一的深红。多个红色方块沿对角线出现：左上是较长期的夏普比率与收益排名，中部较大的一块为短期收益及震荡指标，右下较小的一块是回撤和波动率指标。各块之间颜色多较浅。Hurst 指数及震荡度指数等少数特征对应的行列几乎全白，与其他特征很少相关。
show_with_alt(
    fig,
    (
        "A large square correlation heatmap of the surviving features, rows and columns "
        "in the same clustered order, with a dark red diagonal where each feature "
        "meets itself and a colour bar running from dark blue at minus one through "
        "white at zero to dark red at plus one. Several red blocks sit along the "
        "diagonal where groups of related features correlate strongly with one "
        "another: a block of longer-horizon Sharpe ratios and return ranks at the top "
        "left, a larger block of short-horizon returns and oscillators through the "
        "middle, and a smaller group of drawdown and volatility measures at the bottom "
        "right. Between the blocks the field is mostly pale, and a few features such "
        "as the Hurst exponent and the choppiness index sit in near-white rows and "
        "columns, correlating little with anything else."
    ),
)

# %% [markdown] tags=[]
# 明显的方块表明某些特征实质上测量同一件事。块内相关性高，选取一个代表便能捕捉共享信号；块间相关性较低，表明存在真正的多样性。

# %% tags=[]
# 分配聚类标签，并在每簇选取 |IC| 最高者。
N_CLUSTERS = 10
clusters = fcluster(link, N_CLUSTERS, criterion="maxclust")

# 显示文字：=== 因子聚类（`{N_CLUSTERS}` 组）===
print(f"\n=== Factor Clusters ({N_CLUSTERS} groups) ===\n")
representatives = []

for c in range(1, N_CLUSTERS + 1):
    cluster_factors = [cluster_features[i] for i, clust in enumerate(clusters) if clust == c]
    if not cluster_factors:
        continue
    best = max(cluster_factors, key=lambda f: abs(ic_scores[f]))
    representatives.append(best)

    print(f"Cluster {c}:")
    for f in cluster_factors:
        marker = "  →" if f == best else "   "
        print(f"  {marker} {f}: IC = {ic_scores[f]:.4f}")

print(f"\nRepresentatives: {representatives}")

# %% [markdown] tags=[]
# <a id="multiple-testing-correction-bh-fdr"></a>
#
# ## 多重检验校正（BH-FDR）
#
# 同时检验很多特征时，一部分会因偶然而显著。Benjamini–Hochberg 方法控制期望错误发现率。
#
# **推断方法**：送入 BH-FDR 的 p 值来自各特征日度 IC 序列的 **Newey–West HAC** t 统计量，与上表及 `06_robustness_sensitivity.py` 的主要指标一致。若使用独立同分布假设下的 t 值，会高估显著性，因为日 IC 受共同慢因子和重叠信息集的影响。

# %% tags=[]
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr

ic_pvalues = []
ic_feature_names = []
for col in all_feature_cols:
    # 重用 IC 排名时的有限值与方差检查，以免退化序列产生 NaN 的 p 值。这种无效值仍会增大 BH 的分母，使每个有效特征按名次适用的阈值更严。
    daily_ics = finite_daily_ics(col)
    if daily_ics is None:
        continue
    nw = sm.OLS(daily_ics, np.ones(len(daily_ics))).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_MAXLAGS}
    )
    p_val = float(nw.pvalues[0])
    if not np.isfinite(p_val):
        continue
    ic_pvalues.append(p_val)
    ic_feature_names.append(col)

if ic_pvalues:
    bh_result = benjamini_hochberg_fdr(ic_pvalues, alpha=FDR_ALPHA, return_details=True)

    n_significant_raw = sum(p < FDR_ALPHA for p in ic_pvalues)
    n_significant_fdr = sum(bh_result["rejected"])

    # 显示文字：检验特征数：`{len(ic_pvalues)}`
    print(f"Features tested:                 {len(ic_pvalues)}")
    # 显示文字：原始 p<`{FDR_ALPHA}` 时显著：`{n_significant_raw}`
    print(f"Significant at p<{FDR_ALPHA} (raw):     {n_significant_raw}")
    # 显示文字：经 BH-FDR 校正后仍显著：`{n_significant_fdr}`
    print(f"Significant after BH-FDR:        {n_significant_fdr}")
    # 显示文字：避免的错误发现数：`{n_significant_raw - n_significant_fdr}`（译注：该差值是校正后不再显著的项数，无法据此确定其中实际有多少项属于错误发现。）
    print(f"False discoveries prevented:     {n_significant_raw - n_significant_fdr}")

    survivors = [ic_feature_names[i] for i, r in enumerate(bh_result["rejected"]) if r]
    if survivors:
        # 显示文字：通过 FDR 校正的特征：
        print("\nFeatures surviving FDR correction:")
        for f in survivors:
            print(f"  - {f}")

# %% [markdown] tags=[]
# <a id="selection-pipeline"></a>
#
# ## 筛选流程
#
# 按顺序执行：先用相关性筛选去除明显冗余，再用聚类为每组近似重复项选一名代表，最后用 IC 阈值保留有预测能力的代表项。

# %% tags=[]
# 对 §4 选出的各簇代表应用 IC 筛选。
kept_after_ic = [f for f in representatives if abs(ic_scores[f]) >= IC_THRESHOLD]

# 显示文字：对代表项进行 IC 筛选（|IC| >= `{IC_THRESHOLD}`）：
print(f"IC Filtering of representatives (|IC| >= {IC_THRESHOLD}):")
# 显示文字：代表项数量：`{len(representatives)}` 个特征
print(f"  Representatives: {len(representatives)} features")
# 显示文字：IC 筛选后：`{len(kept_after_ic)}` 个特征
print(f"  After IC filter: {len(kept_after_ic)} features")

# %% tags=[]
# 将保留的代表按 |IC| 排序，并设前 K 项上限。
TOP_K = 10
final_features = sorted(kept_after_ic, key=lambda f: abs(ic_scores[f]), reverse=True)[:TOP_K]

# 显示文字：所选特征（`{len(final_features)}` 个）：
print(f"\nSelected Features ({len(final_features)}):")
for i, f in enumerate(final_features, 1):
    print(f"  {i:2d}. {f} (IC={ic_scores[f]:.4f})")

# %% [markdown] tags=[]
# <a id="stability-selection-via-bootstrap-ic"></a>
#
# ## 通过自助抽样 IC 选择稳定特征
#
# 稳定性选择要问：重新抽样后，某个特征的 IC 是否仍保持同一符号，还是只由少数时段撑起？每份自助样本有放回地抽取行，再计算合并样本的 IC。对每个特征，表中给出各次抽样 IC 的均值、标准差、均值与标准差之比（信息比率）、IC 为正的抽样占比，以及与该特征主要方向一致的抽样占比。
#
# 筛选使用最后一项，须与倒数第二项区分。上游始终按 IC **绝对值**排序：簇代表取 |IC| 最大者，阈值同样施加于 |IC|。稳定的负向预测关系也有价值，只需反转信号。如果要求正 IC 样本占比达标，就会专门剔除这些负向特征，与前面的选择矛盾。因此分别统计严格为正和严格为负的比例，取较大者作为符号一致性。表中所报方向也来自这两个计数，不能用平均 IC 的符号代替。少数较大的负读数可以将均值拉成负数，即使多数抽样其实为正；这种情况下按均值标注，反而会把只在少数样本为负的特征说成多数为负。
#
# `STABILITY_MIN_SIGN_CONSISTENCY_PCT` 在参数单元声明并在下方实际执行，笔记本输出哪些特征达标。筛选的保留集会替换 `final_features`，使后面的模型拟合、重要性分析、相关性核查、汇总计数以及两份导出的 Parquet 文件都使用缩小后的集合。如果门槛只改变一张打印的表，导出名单就会与笔记本呈现的选择不一致。
#
# > **局限**：下方自助抽样以单行（日期 × 证券）为单位，混合不同日期。更严格的方法是按*日期*成块抽样，保留横截面结构。这里的合并抽样适合作快速筛选，生产系统应采用考虑时间结构的重采样。


# %% tags=[]
def bootstrap_ic(
    df: pl.DataFrame,
    feature_cols: list[str],
    return_col: str = "fwd_return_1m",
    n_bootstrap: int = 50,
    sample_frac: float = BOOTSTRAP_SAMPLE_FRAC,
) -> pl.DataFrame:
    # 中文说明
    # 在多次自助抽样中计算 IC，以评估稳定性。
    #
    # 通过 ``set_global_seeds(SEED)`` 使用前言设置的 NumPy 全局随机种子。
    """Compute IC across bootstrap samples to assess stability.

    Uses the global numpy seed set in the preamble via ``set_global_seeds(SEED)``.
    """
    n_samples = len(df)
    sample_size = int(n_samples * sample_frac)

    results = {f: [] for f in feature_cols}

    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, size=sample_size, replace=True)
        sample = df[indices.tolist()]
        y = sample[return_col].to_numpy()

        for col in feature_cols:
            x = sample[col].to_numpy()
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 30:
                results[col].append(np.nan)
                continue
            ic = pooled_ic(x[mask], y[mask])
            results[col].append(ic)

    stability_data = []
    for col in feature_cols:
        ics = np.array(results[col])
        valid = ics[~np.isnan(ics)]
        if len(valid) == 0:
            continue
        # 报告的方向和符号一致占比来自同一对计数；为何不能由均值决定方向，见单元上方的说明。
        share_positive = float(np.mean(valid > 0))
        share_negative = float(np.mean(valid < 0))
        stability_data.append(
            {
                "feature": col,
                "ic_mean": np.mean(valid),
                "ic_std": np.std(valid),
                "ic_ir": np.mean(valid) / (np.std(valid) + 1e-8),
                "positive_pct": share_positive * 100,
                "sign_consistency_pct": max(share_positive, share_negative) * 100,
                "reference_sign": "positive" if share_positive >= share_negative else "negative",
            }
        )

    if not stability_data:
        return pl.DataFrame(
            {
                "feature": [],
                "ic_mean": [],
                "ic_std": [],
                "ic_ir": [],
                "positive_pct": [],
                "sign_consistency_pct": [],
                "reference_sign": [],
            }
        )
    return pl.DataFrame(stability_data).sort("ic_ir", descending=True)


# %% tags=[]
stability = bootstrap_ic(df=analysis, feature_cols=final_features, n_bootstrap=N_BOOTSTRAP)
# 显示文字：稳定性选择（`{N_BOOTSTRAP}` 份自助样本）：
print(f"Stability Selection ({N_BOOTSTRAP} bootstrap samples):")
print(stability)

# 实际执行声明的门槛，不能只留在说明文字中。
stable_features = stability.filter(
    pl.col("sign_consistency_pct") >= STABILITY_MIN_SIGN_CONSISTENCY_PCT
)
print()
# 显示文字：至少 `{STABILITY_MIN_SIGN_CONSISTENCY_PCT:.0f}`% 的样本保持同一符号的特征：`{len(stability)}` 个中有 `{len(stable_features)}` 个
print(
    f"features holding one sign in at least {STABILITY_MIN_SIGN_CONSISTENCY_PCT:.0f}% of "
    f"samples: {len(stable_features)} of {len(stability)}"
)
for _row in stable_features.iter_rows(named=True):
    # 显示文字：`{_row['feature']:<32}`：在 `{_row['sign_consistency_pct']:5.1f}`% 的样本中为 `{_row['reference_sign']:>8}`
    print(
        f"  {_row['feature']:<32} {_row['reference_sign']:>8} in "
        f"{_row['sign_consistency_pct']:5.1f}% of samples"
    )

# 筛选步骤应当缩小后续处理的集合，见该单元上方说明。
_dropped = [f for f in final_features if f not in set(stable_features["feature"].to_list())]
if not len(stable_features):
    raise ValueError(
        "no feature holds one sign in "
        f"{STABILITY_MIN_SIGN_CONSISTENCY_PCT:.0f}% of bootstrap samples; nothing survives "
        "selection, so there is no feature set to carry forward"
    )
final_features = [f for f in final_features if f in set(stable_features["feature"].to_list())]
print()
# 显示文字：稳定性筛选后继续保留：`{len(final_features)}`
print(f"carried forward after the stability cut: {len(final_features)}")
if _dropped:
    # 显示文字：在此剔除：`{', '.join(_dropped)}`
    print(f"dropped here: {', '.join(_dropped)}")

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 6))
stab_pd = stability.to_pandas()
ax.errorbar(
    stab_pd["feature"],
    stab_pd["ic_mean"],
    yerr=stab_pd["ic_std"],
    fmt="o",
    capsize=5,
    capthick=2,
    markersize=8,
)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_xlabel("Feature")
# 显示文字：平均 IC ± 标准差
ax.set_ylabel("Mean IC ± Std")
# 显示文字：特征 IC 的自助抽样稳定性
ax.set_title("Feature IC Stability (Bootstrap)")
plt.xticks(rotation=45, ha="right")
# 显示文字：误差棒图横轴为八个已选特征，名称倾斜显示，纵轴为自助抽样平均 IC，实线标出零。实心标记表示均值，短竖线为跨抽样的一个标准差。误差范围相对很小，排序清晰。特征自左向右按均值从高到低排列。最左四项明显为正，归一化真实波幅居首；最右四项为负，末项是布林带百分比位置指标。
show_with_alt(
    fig,
    (
        "An error-bar chart with the eight selected features along the horizontal axis, "
        "their names angled, and mean bootstrap information coefficient on the "
        "vertical axis against a solid line at zero. Each feature is a filled marker "
        "with a short vertical bar for one standard deviation across bootstrap "
        "samples; the bars are small enough that the ordering is unambiguous. The "
        "features are sorted left to right from the highest mean to the lowest. The "
        "leftmost four sit clearly above zero, led by the normalised true range, and "
        "the rightmost four sit below it, ending with a Bollinger percent-b measure."
    ),
)

# %% [markdown] tags=[]
# <a id="ml-based-feature-importance"></a>
#
# ## 基于机器学习的特征重要性
#
# 除 IC 排名外，机器学习模型还能识别具有非线性预测能力的特征。这里快速拟合一个 LightGBM 模型，并将其特征重要性与上面的 IC 排名比较。

# %% tags=[]
from ml4t.diagnostic.metrics import analyze_ml_importance

ml_data = analysis.select(["timestamp", "symbol"] + final_features + ["fwd_return_1m"]).drop_nulls()
# 使用带列名的数据表拟合，而非无标签数组。这样 LightGBM 会记录真实特征名，置换重要性也用相同名称重新预测，结果可根据特征而非列位置识别。
X = ml_data.select(final_features).to_pandas()
y = ml_data["fwd_return_1m"].to_numpy()

if len(X) > 100:
    from lightgbm import LGBMRegressor

    lgbm = LGBMRegressor(n_estimators=100, max_depth=5, verbose=-1, random_state=SEED)
    lgbm.fit(X, y)

    importance_result = analyze_ml_importance(
        model=lgbm,
        X=X,
        y=y,
        feature_names=final_features,
        methods=["mdi", "pfi"],
    )

    # 显示文字：=== 基于机器学习的特征重要性（LightGBM）===
    print("=== ML Feature Importance (LightGBM) ===\n")
    # 显示文字：综合排名前 10 的特征：`{importance_result['consensus_ranking'][:10]}`
    print(f"Consensus top features: {importance_result['consensus_ranking'][:10]}")
    # 显示文字：已运行的方法：`{importance_result['methods_run']}`
    print(f"Methods run: {importance_result['methods_run']}")
    if importance_result.get("method_agreement"):
        # 显示文字：方法间一致程度：`{importance_result['method_agreement']}`
        print(f"Method agreement: {importance_result['method_agreement']}")
    print(f"\n{importance_result['interpretation']}")

# %% [markdown] tags=[]
# **解读**：MDI（不纯度平均下降）衡量各特征在树集成中减少多少预测误差；PFI（置换特征重要性）衡量打乱特征后预测表现下降多少。在 IC 与模型重要性排名中均靠前的特征，是最有希望用于生产的候选。

# %% [markdown] tags=[]
# <a id="post-selection-verification"></a>
#
# ## 筛选后验证

# %% [markdown] tags=[]
# 筛选的目标是避免留下彼此近似重复的特征。是否达成可以测量：下方热图显示保留项中所有两两相关系数，单元另打印最大值。应将这个数与 `CORR_THRESHOLD` 对照，这是相关性筛选真正执行的门槛。若最大值远低于门槛，说明聚类比单靠配对筛选进一步去除了冗余；若最大值接近门槛，说明保留集中仍有一对接近上限、但满足条件的特征。

# %% tags=[]
selected_matrix = features_df.select(final_features).drop_nulls()
corr_after = selected_matrix.corr().to_numpy()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_after, dtype=bool), k=1)
sns.heatmap(
    corr_after,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
    xticklabels=final_features,
    yticklabels=final_features,
    cbar_kws={"label": "Correlation"},
)
# 显示文字：已选特征：剩余相关性
ax.set_title("Selected features: residual correlation")
# 显示文字：八个已选特征的下三角相关性热图。单元格标注两位小数，色条从负一的蓝色经白色过渡至正一的红色。主对角线为一，呈深红。非对角线颜色普遍较浅，相关最强的一对是两个跳过近期的动量特征，其次是二者分别与距五十二周低点的距离之间的相关。其他配对大多接近白色，若干略为负相关，包括归一化真实波幅与各动量特征的配对。
show_with_alt(
    fig,
    (
        "A lower-triangular correlation heatmap of the eight selected features, each "
        "cell annotated with its correlation to two decimal places and shaded from "
        "blue through white to red by a colour bar spanning minus one to plus one. "
        "The diagonal is dark red at one. Off the diagonal the shading is pale, with "
        "the strongest pair being the two skip-recent momentum features, followed by "
        "each of those against the distance from the fifty-two week low. The "
        "remaining pairs sit near white, and several are mildly negative, including "
        "the normalised true range against each momentum feature."
    ),
)

np.fill_diagonal(corr_after, 0)
max_corr = np.abs(corr_after).max()
_i, _j = np.unravel_index(np.abs(corr_after).argmax(), corr_after.shape)
# 显示文字：最大剩余相关系数：`{max_corr:.3f}`（使用的阈值为 `{CORR_THRESHOLD}`）
print(f"Max remaining correlation: {max_corr:.3f} (threshold was {CORR_THRESHOLD})")
# 显示文字：对应特征：`{final_features[_i]}` 与 `{final_features[_j]}`
print(f"  between {final_features[_i]} and {final_features[_j]}")

# %% [markdown] tags=[]
# <a id="selection-summary-and-output"></a>
#
# ## 筛选汇总与输出

# %% tags=[]
print("=" * 60)
print("FEATURE SELECTION REPORT")
print("=" * 60)
# 显示文字：初始特征：`{len(all_feature_cols)}`
print(f"\nInitial Features:           {len(all_feature_cols)}")
# 显示文字：相关性筛选后：`{len(kept_after_corr)}`
print(f"After Correlation Filter:   {len(kept_after_corr)}")
# 显示文字：各簇代表数：`{len(representatives)}`
print(f"Cluster Representatives:    {len(representatives)}")
# 显示文字：IC 筛选后：`{len(kept_after_ic)}`
print(f"After IC Filter:            {len(kept_after_ic)}")
# 显示文字：最终选中：`{len(final_features)}`
print(f"Final Selected:             {len(final_features)}")
# 显示文字：剔除比例：`{100 * (1 - len(final_features) / len(all_feature_cols)):.1f}`%
print(f"Removal Rate:               {100 * (1 - len(final_features) / len(all_feature_cols)):.1f}%")
print("\n" + "-" * 60)
print("SELECTED FEATURES FOR CHAPTER 9")
print("-" * 60)

for i, f in enumerate(final_features, 1):
    ic = ic_scores[f]
    stab_row = stability.filter(pl.col("feature") == f)
    ic_ir = stab_row["ic_ir"][0] if len(stab_row) > 0 else np.nan
    print(f"{i:2d}. {f:30s} IC={ic:+.4f}  IC_IR={ic_ir:.2f}")

print("=" * 60)

# %% tags=[]
# 保存已选特征供第 9 章使用。
OUTPUT_DIR = get_output_dir(8, "feature_selection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

selected_df = pl.DataFrame(
    {"feature": final_features, "ic": [ic_scores[f] for f in final_features]}
)
selected_df.write_parquet(OUTPUT_DIR / "selected_features.parquet")

filtered_features = features_df.select(["timestamp", "symbol"] + final_features)
filtered_features.write_parquet(OUTPUT_DIR / "features_selected.parquet")

# 显示文字：已将所选特征保存至 `{OUTPUT_DIR}`
print(f"Saved selected features to {OUTPUT_DIR}")
# 显示文字：- selected_features.parquet：`{len(final_features)}` 个特征
print(f"  - selected_features.parquet: {len(final_features)} features")
print(f"  - features_selected.parquet: {filtered_features.shape}")

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **横截面 IC**适合评估因子，因为合并 IC 会把时间序列漂移与预测能力混在一起。
# 2. **相关性筛选**以 `CORR_THRESHOLD` 为阈值去掉明显冗余；**聚类**可识别同一特征族中较隐蔽的近似重复项。
# 3. **采用平均连接或完全连接**处理基于相关性的距离；Ward 假设欧几里得几何，不适合这里。
# 4. **BH-FDR 配合经 HAC 调整的 p 值**，能在大量候选中控制错误发现。输入 p 值来自各特征日 IC 序列的 Newey–West t 统计量，因为日 IC 有序列相关，不采用独立同分布的 t 值。若不做多重检验校正，在单项检验中，即使零假设成立，也约有与所选显著性水平相当比例的特征仅因偶然而显著。FDR_ALPHA 用于指定并校正错误发现水平。
# 5. **自助抽样稳定性**能区分重采样时 IC 保持同一符号的特征和依赖少数时段的特征。方向不必为正，因为整套筛选都按 |IC| 排名。
# 6. 同时在 IC 与机器学习重要性排名中靠前的特征，是最有希望用于生产的候选。
#
# **下一步**：`06_robustness_sensitivity`，研究参数敏感性与按市场状态分析。
