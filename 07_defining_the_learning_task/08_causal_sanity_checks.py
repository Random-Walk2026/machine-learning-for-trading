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
# <a id="mechanism-plausibility-checks-for-feature-triage"></a>
#
# # 特征初筛：检验假设机制是否说得通
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.5 从相关性到因果性
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇用**轻量级证伪检验**评估特征。它们补充 §7.3 中基于相关性的 IC 分析，检查所观察到的特征与结果之间的关联，是否与提出的机制*相符*。
#
# **重要**：这些检查不能识别因果效应。它们是由机制推理指导的稳健性诊断，每次只检验一个特征与结果的组合，无法检测多变量混杂。正式的因果识别将在第 15 章介绍。
#
# 先进行一次**特征 × 期限扫描**，扩展 [`07_multiple_testing`](07_multiple_testing.ipynb) 的 ETF 结果。上一篇在 5 天期限上没有特征通过 BH-FDR。这次搜索扩大为 10 个特征 × 3 个期限，并将 30 项检验一起校正。在动量特征中，只有长回溯期的两项（252 天和 12-1）通过，而且都在 5 天期限。它们最大的 IC 出现在 21 天期限，但在那里没有突破校正后的阈值。用 92 只 ETF 的 14 年数据，结果比经典文献（Jegadeesh 和 Titman，1993；Asness 等，2013）可能让人预期的弱，报告时应据实说明。随后从扫描中选两个特征实施三项诊断：
#
# - **12-1 动量**（12 个月收益，跳过最近一个月）：初筛后值得继续，但附有可操作的限制。它包含确实存在的横截面信息（滞后 0 时最强），不能预测美国国债收益，但效果集中在低波动状态。
# - **短期反转**（1 天收益率取负）：未通过初筛。在 21 天期限上没有显著 IC，唯一显著的格子又未通过第 4.1 节的标签窗口平移检查。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 对多个特征和期限扫描 IC，找出哪里可能存在信号。
# 2. 使用有向无环图（DAG）的术语描述假设机制，包括混杂变量、中介变量和碰撞变量。
# 3. 实现时间安慰剂检验（平移特征，检查 IC 半衰期）。
# 4. 检查共同驱动因素（与机制无关的结果应不受预测）。
# 5. 评估市场状态异质性（按 VIX 划分状态，比较 IC 稳定性）。
# 6. 将结果解读为初筛决策：继续、修订或停止。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §7.5 在 `etfs` 证券池中，对两个特征和 21 天前瞻收益率标签实施三项核心检查。本篇生成正文示例引用的特征扫描热力图和双特征诊断。
#
# **前置条件**：[`05_signal_evaluation`](05_signal_evaluation.ipynb) 和 [`06_ic_inference`](06_ic_inference.ipynb) 介绍 IC 分析，[`07_multiple_testing`](07_multiple_testing.ipynb) 说明为何要扩展期限范围。

# %% tags=[]
# 中文说明
# 用于特征初筛的机制合理性检查。
"""Mechanism Plausibility Checks for Feature Triage."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.multitest import multipletests

from data import load_etfs, load_macro
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
START_DATE = "2010-01-01"
# 置换检验能分辨的最小 p 值为 1/(B+1)。B=200 时下限为 0.005，分辨率比本篇要报告的显著性水平更粗。
N_PERMUTATIONS = 1000
# 相对于章节所在目录解析路径。执行器将 cwd 设为章节目录，若写死仓库相对路径，生成的文件就会多嵌套一级目录。
OUTPUT_DIR = get_chapter_dir(7) / "output"

# %% tags=[]
set_global_seeds(SEED)


# %% [markdown] tags=[]
# <a id="motivation-why-expand-the-search"></a>
#
# ## 动机：为什么扩大搜索范围？
#
# [`07_multiple_testing`](07_multiple_testing.ipynb) 的多重检验扫描发现，在 ETF 的 5 天期限上，13 个短回溯期特征中有 0 个通过 BH-FDR 校正。有两种可能的解释：这些特征确实不含预测信息，或者对于一个包含 100 项资产的证券池，5 天的期限太短，难以观察到横截面预测能力。已有充分证据表明，跨资产动量存在于月度及更长期限（Asness、Moskowitz 和 Pedersen，2013），但在周频上基本观察不到。
#
# 为区分这两种解释，我们在三个期限（5 天、21 天、63 天）上扫描 10 个特征。通过这次实证扫描，确定哪些特征与期限的组合含有信号，再从中选出两项进行后续的机制合理性检验。

# %% [markdown] tags=[]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 这里采用完整 ETF 证券池中约 92 项非债券资产，并从 FRED 宏观数据库载入 VIX，用于按市场状态分组。分析证券池剔除美国国债 ETF，但保留 IEF 作为共同驱动因素检验的对照。

# %% tags=[]
etfs = load_etfs()

END_DATE = date(2024, 1, 1)

etfs = etfs.filter(
    (pl.col("timestamp") >= date.fromisoformat(START_DATE)) & (pl.col("timestamp") < END_DATE)
).sort(["symbol", "timestamp"])

# 显示文字：ETF 证券池：`{etfs['symbol'].n_unique()}` 个证券代码，`{len(etfs):,}` 行
print(f"ETF universe: {etfs['symbol'].n_unique()} symbols, {len(etfs):,} rows")
# 显示文字：日期范围：`{etfs['timestamp'].min()}` 至 `{etfs['timestamp'].max()}`
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %% tags=[]
# 加载 VIX，用于按市场状态分组
vix_raw = load_macro(series=["vixcls"])
vix = vix_raw.filter(
    (pl.col("timestamp") >= date.fromisoformat(START_DATE)) & (pl.col("timestamp") < END_DATE)
).drop_nulls(subset=["vixcls"])

# 显示文字：VIX：`{len(vix):,}` 条观测
print(f"VIX: {len(vix):,} observations")
# 显示文字：VIX 范围：`{vix['vixcls'].min():.1f}` 至 `{vix['vixcls'].max():.1f}`
print(f"VIX range: {vix['vixcls'].min():.1f} to {vix['vixcls'].max():.1f}")

# %% tags=[]
# 计算美国国债的 21 天前瞻收益率（共同驱动对照）
TREASURY_SYMBOL = "IEF"  # 7–10 年期美国国债 ETF
LABEL_HORIZON = 21  # 天

treasury_fwd = (
    etfs.filter(pl.col("symbol") == TREASURY_SYMBOL)
    .sort("timestamp")
    .with_columns(
        (pl.col("close").shift(-LABEL_HORIZON) / pl.col("close")).log().alias("treasury_fwd_return")
    )
    .select(["timestamp", "treasury_fwd_return"])
    .drop_nulls()
)

# 在这里明确报错，避免问题悄然传到下游；见上方说明。
if treasury_fwd.is_empty():
    raise ValueError(
        f"No {TREASURY_SYMBOL} rows between {START_DATE} and {END_DATE}, so the "
        f"shared-driver control cannot be built and the analysis frame would be empty. "
        f"Universe contains: {sorted(etfs['symbol'].unique().to_list())}"
    )

# %% [markdown] tags=[]
# <a id="compute-features-and-labels"></a>
#
# ### 计算特征与标签
#
# 共同驱动对照序列通过内连接并入。因此若缺少国债序列，并非分析的说服力稍弱，而是整个面板会变空，此后的统计量都没有数据可算。下方加载时会明确报错，避免直到后续某一列首次缺失时才失败。
#
# 计算四类共 10 个特征（动量、反转、趋势、波动率），以及三个期限（5 天、21 天、63 天）的前瞻收益率。所有特征只使用时点 $t$ 当时已知的数据，避免前视。12-1 动量遵循学术惯例，跳过最近一个月，以免混入短期反转的影响。

# %% tags=[]
# 从分析证券池中剔除美国国债和其他债券 ETF
TREASURY_SYMBOLS = ["IEF", "TLT", "SHY", "AGG", "BND", "TIP", "GOVT", "BNDX", "VGSH"]

analysis = (
    etfs.filter(~pl.col("symbol").is_in(TREASURY_SYMBOLS))
    .with_columns(
        # 用于计算波动率的日收益率
        pl.col("close").pct_change().over("symbol").alias("daily_ret"),
    )
    .with_columns(
        # ── 动量特征 ──
        (pl.col("close") / pl.col("close").shift(21).over("symbol")).log().alias("mom_21d"),
        (pl.col("close") / pl.col("close").shift(63).over("symbol")).log().alias("mom_63d"),
        (pl.col("close") / pl.col("close").shift(126).over("symbol")).log().alias("mom_126d"),
        (pl.col("close") / pl.col("close").shift(252).over("symbol")).log().alias("mom_252d"),
        # 12-1：跳过最近一个月（Jegadeesh–Titman 惯例）
        (pl.col("close").shift(21).over("symbol") / pl.col("close").shift(252).over("symbol"))
        .log()
        .alias("mom_12_1"),
        # 历史波动率（126 天，已年化）
        (pl.col("daily_ret").rolling_std(126).over("symbol") * np.sqrt(252)).alias("vol_126d"),
        # ── 反转特征 ──
        (pl.col("close").shift(1).over("symbol") / pl.col("close")).log().alias("rev_1d"),
        (pl.col("close").shift(5).over("symbol") / pl.col("close")).log().alias("rev_5d"),
        # ── 趋势 ──
        (
            (pl.col("close") - pl.col("close").rolling_mean(200).over("symbol"))
            / pl.col("close").rolling_mean(200).over("symbol")
        ).alias("dist_200ma"),
        # ── 波动率 ──
        (
            pl.col("daily_ret").rolling_std(20).over("symbol")
            / pl.col("daily_ret").rolling_std(60).over("symbol")
        ).alias("rvol_ratio"),
        # ── 前瞻收益率（标签）──
        (pl.col("close").shift(-5).over("symbol") / pl.col("close")).log().alias("fwd_5d"),
        (pl.col("close").shift(-21).over("symbol") / pl.col("close")).log().alias("fwd_21d"),
        (pl.col("close").shift(-63).over("symbol") / pl.col("close")).log().alias("fwd_63d"),
    )
)

# %% tags=[]
# 经风险调整的特征与标签别名（依赖上一步的 vol_126d）
analysis = analysis.with_columns(
    (pl.col("mom_126d") / pl.col("vol_126d")).alias("adj_mom_126d"),
    pl.col("fwd_21d").alias("forward_return"),
)

# %% tags=[]
# 连接 VIX，用于按市场状态分组
analysis = analysis.join(vix, on="timestamp", how="left").drop_nulls(subset=["vixcls"])

# 连接美国国债前瞻收益率，供共同驱动检查使用
analysis = analysis.join(treasury_fwd, on="timestamp", how="left").drop_nulls(
    subset=["treasury_fwd_return"]
)

n_symbols = analysis["symbol"].n_unique()
n_dates = analysis["timestamp"].n_unique()
# 显示文字：分析面板：`{len(analysis):,}` 行，`{n_symbols}` 个证券代码，`{n_dates:,}` 个日期
print(f"Analysis panel: {len(analysis):,} rows, {n_symbols} symbols, {n_dates:,} dates")
if n_dates > 0:
    # 显示文字：横截面规模：每日约 `{len(analysis) // n_dates}` 项资产
    print(f"Cross-section size: ~{len(analysis) // n_dates} assets per date")
else:
    # 显示文字：横截面规模：不适用（连接后没有剩余日期）
    print("Cross-section size: N/A (no dates after join)")

# %% [markdown] tags=[]
# 下方的置换辅助函数先按日期一次性计算两边的秩并标准化。重排资产标识不改变秩，置换也不改变向量的均值和标准差，因此置换后一对向量的 Spearman IC 就是两个标准化秩向量的点积除以观测数。除浮点噪声外，结果与通用相关函数相同，速度则快一个数量级以上。循环对每次置换中的每个日期都要运行一次，这项加速很重要。

# %% [markdown] tags=[]
# <a id="cross-sectional-ic-function"></a>
#
# ## 横截面 IC 函数
#
# 每个日期分别计算各特征与前瞻收益率之间的 Spearman 秩相关，得到逐日 IC 的时间序列。这与 §7.3 的 IC 框架相同。


# %% tags=[]
def _contiguous_groups(sorted_keys: np.ndarray) -> list[np.ndarray]:
    # 中文说明
    # 对于已按键排序的数组，返回每段连续相同键所对应的行索引。
    """Row indices of each run of equal keys, for an array already sorted by key."""
    if len(sorted_keys) == 0:
        return []
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    return np.split(np.arange(len(sorted_keys)), starts[1:])


def block_permutation_null(
    df: pl.DataFrame,
    feature_col: str,
    baseline_ic: float,
    seed: int,
    n_permutations: int,
) -> tuple[np.ndarray, float, float]:
    # 中文说明
    # 计算横截面 IC 的置换零分布，按标签期限分块。
    #
    # 若每日独立打乱资产，就相当于假设逐日 IC 彼此独立，每次置换得到一个跨日期的平均 IC。在零假设下，这些平均 IC 的标准差会按 sigma/sqrt(n_dates) 缩小。这里的标签是每日采样的 LABEL_HORIZON 天前瞻收益，相邻日期的收益窗口除一个交易日外全部重叠。因此收益和逐日 IC 都高度自相关，平均 IC 在零假设下的实际离散程度要大得多。与 05_signal_evaluation 一样，按同一标签期限把交易日分块，每块抽取一次资产映射，块内保持不变。
    #
    # 返回 (null_ics, perm_p, perm_resolution)。p 值为 (r + 1) / (B + 1)。置换 p 值不会严格等于零，因为观测配对本身就属于零假设下的可能排列；做 B 次置换，能分辨的最小值为 1 / (B + 1)。
    """Permutation null for a cross-sectional IC, blocked at the label horizon.

    Shuffling assets independently on each date would imply the per-date ICs are
    independent, so the null mean's spread would shrink like sigma/sqrt(n_dates).
    The labels are LABEL_HORIZON-day forward returns sampled daily - consecutive
    dates share all but one day of return - so both the returns and the per-date
    ICs are strongly autocorrelated and the true spread is far larger. One asset
    relabeling is therefore drawn per block of LABEL_HORIZON sessions and held
    fixed across the block, exactly as ``05_signal_evaluation`` does.

    Returns ``(null_ics, perm_p, perm_resolution)``. The p-value is
    ``(r + 1) / (B + 1)``: a permutation p-value can never be exactly zero, since
    the observed assignment is itself one of the arrangements under the null, and
    with B permutations the finest resolvable value is ``1 / (B + 1)``.
    """
    perm_df = df.drop_nulls([feature_col, "forward_return"]).sort(["timestamp", "symbol"])
    dates_arr = perm_df["timestamp"].to_numpy()
    symbol_codes = perm_df["symbol"].cast(pl.Categorical).to_physical().to_numpy()
    n_symbols = int(symbol_codes.max()) + 1
    feat_arr_p = perm_df[feature_col].to_numpy()
    ret_arr_p = perm_df["forward_return"].to_numpy()

    # 逐日预先计算两边的秩并标准化，详见上方说明。
    def _z(v: np.ndarray) -> np.ndarray | None:
        sd = v.std()
        return (v - v.mean()) / sd if sd > 0 else None

    date_groups = [idx for idx in _contiguous_groups(dates_arr) if len(idx) >= 20]
    feat_ranks, ret_ranks, syms_by_date = [], [], []
    for idx in date_groups:
        fz = _z(stats.rankdata(feat_arr_p[idx]))
        rz = _z(stats.rankdata(ret_arr_p[idx]))
        if fz is None or rz is None:
            continue
        feat_ranks.append(fz)
        ret_ranks.append(rz)
        syms_by_date.append(symbol_codes[idx])

    rng = np.random.default_rng(seed)
    null_ics = []
    for _ in range(n_permutations):
        ic_per_date = []
        block_keys = None
        for i, f_ranks in enumerate(feat_ranks):
            # 只在跨过块边界时重新排列资产标识
            if i % LABEL_HORIZON == 0:
                block_keys = rng.permutation(n_symbols)
            # 块内键向量相同，因此资产到资产的映射在块内不变
            order = np.argsort(block_keys[syms_by_date[i]], kind="stable")
            ic_per_date.append(float(f_ranks @ ret_ranks[i][order]) / len(f_ranks))
        if ic_per_date:
            null_ics.append(np.mean(ic_per_date))

    null_ics = np.array(null_ics)
    n_at_least = int(np.sum(np.abs(null_ics) >= abs(baseline_ic)))
    return null_ics, (n_at_least + 1) / (len(null_ics) + 1), 1.0 / (len(null_ics) + 1)


def compute_cross_sectional_ic(
    df: pl.DataFrame, feature_col: str, outcome_col: str, min_obs: int = 20
) -> tuple[float, float, list[float]]:
    # 中文说明
    # 逐时间戳计算横截面 IC（Spearman 秩相关）。
    #
    # 返回：(mean_ic, t_stat, ic_series)。
    """Compute cross-sectional IC (Spearman) at each timestamp.

    Returns: (mean_ic, t_stat, ic_series)
    """
    groups = df.select("timestamp", feature_col, outcome_col).partition_by(
        "timestamp", as_dict=True
    )

    ic_values = []
    for _key, group in groups.items():
        if len(group) < min_obs:
            continue
        feature = group[feature_col].to_numpy()
        outcome = group[outcome_col].to_numpy()
        if np.std(feature) < 1e-10 or np.std(outcome) < 1e-10:
            continue
        ic, _ = stats.spearmanr(feature, outcome)
        if not np.isnan(ic):
            ic_values.append(ic)

    if not ic_values:
        return np.nan, np.nan, []

    ic_array = np.array(ic_values)
    mean_ic = np.mean(ic_array)
    std_ic = np.std(ic_array, ddof=1)
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_array))) if std_ic > 0 else np.nan

    return mean_ic, t_stat, ic_values


# %% [markdown] tags=[]
# <a id="feature--horizon-scan"></a>
#
# ## 特征 × 期限扫描
#
# 使用经 HAC 调整的推断，在三个前瞻收益期限（5 天、21 天、63 天）上扫描 10 个特征。热力图显示出明显模式：长回溯动量特征（126 天及以上）带有显著的横截面信息，而短期特征无论在哪种期限通常都表现为噪声。

# %% tags=[]
SCAN_FEATURES = [
    ("mom_21d", "21d Momentum"),
    ("mom_63d", "63d Momentum"),
    ("mom_126d", "126d Momentum"),
    ("mom_252d", "252d Momentum"),
    ("mom_12_1", "12-1 Momentum"),
    ("adj_mom_126d", "Risk-Adj. Mom."),
    ("rev_1d", "1d Reversal"),
    ("rev_5d", "5d Reversal"),
    ("dist_200ma", "Dist. 200d MA"),
    ("rvol_ratio", "Vol Ratio 20/60"),
]

SCAN_HORIZONS = [("fwd_5d", "5d"), ("fwd_21d", "21d"), ("fwd_63d", "63d")]

# %% tags=[]
# 执行扫描：对每个特征 × 期限组合计算 IC 和经 HAC 调整的 t 统计量
scan_rows = []
for feat_col, feat_label in SCAN_FEATURES:
    for hz_col, hz_label in SCAN_HORIZONS:
        sub = analysis.drop_nulls(subset=[feat_col, hz_col])
        _, _, ic_series = compute_cross_sectional_ic(sub, feat_col, hz_col)
        if len(ic_series) < 50:
            # 结果为空时仍保留键，确保下方校正会因扫描为空而失败，而非误报缺失列。
            scan_rows.append(
                {
                    "feature_col": feat_col,
                    "feature": feat_label,
                    "horizon": hz_label,
                    "ic": np.nan,
                    "t_hac": np.nan,
                    "p_hac": None,
                }
            )
            continue
        hac = compute_ic_hac_stats(ic_series, label_horizon=int(hz_label[:-1]))
        scan_rows.append(
            {
                "feature_col": feat_col,
                "feature": feat_label,
                "horizon": hz_label,
                "ic": round(hac["mean_ic"], 4),
                "t_hac": round(hac["t_stat"], 2),
                "p_hac": hac["p_value"],
            }
        )

scan_df = pl.DataFrame(scan_rows, schema_overrides={"p_hac": pl.Float64})

# %% [markdown] tags=[]
# <a id="correcting-the-scan-for-multiple-testing"></a>
#
# ### 为扫描进行多重检验校正
#
# 上面不是只做了一次检验，而是网格每个单元格各做一次。按常规显著性水平，这样大小的网格即使只有噪声，也预期会出现一两个假阳性，具体计数见下方。因此逐格看到 `|t| > 2` 就宣布发现，正是 [`07_multiple_testing`](07_multiple_testing.ipynb) 要避免的错误。这里对全网格应用 Benjamini–Hochberg 错误发现率控制，并以校正后的决策而非原始阈值标注显著性。

# %% tags=[]
scan_valid = scan_df.drop_nulls("p_hac")
bh_reject, bh_qvalues = multipletests(scan_valid["p_hac"].to_numpy(), alpha=0.05, method="fdr_bh")[
    :2
]
scan_df = scan_df.join(
    scan_valid.select("feature", "horizon").with_columns(
        q_bh=pl.Series(bh_qvalues), sig_bh=pl.Series(bh_reject)
    ),
    on=["feature", "horizon"],
    how="left",
)

n_raw = int((scan_df["p_hac"] < 0.05).sum())
n_bh = int(scan_df["sig_bh"].fill_null(False).sum())
# 显示文字：扫描中的检验数：`{len(scan_valid)}`
print(f"Tests in the scan: {len(scan_valid)}")
# 显示文字：原始 p < 0.05 的显著项数：`{n_raw}`
print(f"Significant at raw p < 0.05:        {n_raw}")
# 显示文字：经 BH 控制 FDR 后的显著项数：`{n_bh}`
print(f"Significant after BH FDR control:   {n_bh}")
# 显示文字：如果 30 个原假设全部为真，预期假阳性数：`{0.05 * len(scan_valid):.1f}`
print(f"Expected false positives if all 30 were null: {0.05 * len(scan_valid):.1f}")

# %% tags=[]
# 热力图：特征 × 期限组合的 HAC t 统计量
feat_labels = [f[1] for f in SCAN_FEATURES]
hz_labels = [h[1] for h in SCAN_HORIZONS]

# 为热力图构造矩阵
z_matrix = []
text_matrix = []
for feat_label in feat_labels:
    row_z = []
    row_text = []
    for hz_label in hz_labels:
        match = scan_df.filter((pl.col("feature") == feat_label) & (pl.col("horizon") == hz_label))
        t_val = match["t_hac"][0] if len(match) > 0 else np.nan
        ic_val = match["ic"][0] if len(match) > 0 else np.nan
        sig_bh = (
            bool(match["sig_bh"][0]) if len(match) > 0 and match["sig_bh"][0] is not None else False
        )
        row_z.append(t_val if not np.isnan(t_val) else 0)
        # 星号根据全部 30 个格子一起做 BH 校正的结果标注，而非依据 |t| > 2
        sig = "*" if sig_bh else ""
        row_text.append(f"IC={ic_val:.3f}<br>t={t_val:.1f}{sig}" if not np.isnan(t_val) else " - ")
    z_matrix.append(row_z)
    text_matrix.append(row_text)

# %% tags=[]
fig = go.Figure(
    data=go.Heatmap(
        z=z_matrix,
        x=hz_labels,
        y=feat_labels,
        text=text_matrix,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorscale="RdBu",
        zmid=0,
        zmin=-5,
        zmax=5,
        colorbar=dict(title="HAC t-stat"),
    )
)
# 显示文字：按特征和期限展示的横截面 IC 与 HAC t 统计量
# 显示文字：前瞻收益期限
fig.update_layout(
    title="Cross-sectional IC and HAC t-statistic by feature and horizon",
    xaxis_title="Forward Return Horizon",
    height=450,
    width=760,
    # 特征名较长，若不留足左边距就会被裁切
    margin=dict(l=150),
    yaxis=dict(autorange="reversed"),
)
# 显示文字：十个候选特征 × 三个前瞻收益期限的热力图，每格标注平均 IC 和 HAC t 统计量，色标以零为中心从红到蓝。大部分格子的色彩较浅，表示 t 值接近零。最深蓝的两个格子位于最短期限一列，对应回溯期最长的两个动量特征；其他位置另有少数中蓝色格子。三个格子标有星号，表示通过错误发现率校正，全部位于最短期限列：两项长回溯期动量和一日反转。网格顶部有两个浅红色格，对应小幅负 IC。
show_plotly_with_alt(
    fig,
    alt=(
        "A heatmap of ten candidate features against three forward-return horizons, each "
        "cell annotated with its mean IC and HAC t-statistic and shaded on a "
        "red-to-blue diverging scale centred on zero. Most of the grid is pale, meaning "
        "t-statistics near zero. The darkest blue cells sit in the shortest-horizon "
        "column, on the two longest momentum features, and a handful of mid-blue cells "
        "appear elsewhere. Three cells carry an asterisk marking survival of the "
        "false-discovery correction, and all three are in that shortest-horizon column: "
        "the two long-lookback momentum features and the one-day reversal. Two cells at "
        "the top of the grid are faintly red, marking small negative ICs."
    ),
)

# %% [markdown] tags=[]
# **扫描结果。** 应以星号判断哪些格子通过了校正，不能只看 $|t| > 2$。通过原始显著性检验的格子数是通过全网格校正的两倍。通过校正的格子数，与同样多项检验在原假设全部成立时仅凭偶然就可能出现的显著结果数相近。上方的校正表旁列出了相应计数。
#
# 1. **通过校正的格子全部位于最短期限**，对应两个长回溯期动量特征和一日反转。下文的标签平移检验会排除一日反转，留下两个动量特征供后续研究。
# 2. **21 天期限的格子均未通过校正**，尽管全网格最大的两个 IC 都在这一列。对于这么多项检验，即使 IC 较大，t 值仅略高于 2 也不足以通过校正。这里的证据*弱于*本章后续示例所需的证据。下文仍将深入分析 12-1 动量在 21 天期限上的表现，但解读时应注意，效应虽大，统计显著性却处于临界水平。
# 3. **在最长期限上，信号减弱。** 在这一期限，价格偏离 200 天移动平均线的程度对应最大的 t 值，各动量项的 t 值都低于它。这与动量主要体现为月度而非季度效应相符。
# 4. **短回溯期特征和非动量特征总体上表现为噪声。** 短期动量、经风险调整的动量、五日反转和波动率比值在所有受测期限上的 t 值都未达到 2。
#
# 若仅按网格中的 $|t| > 2$ 判定，认定的发现数会翻倍，其中有两项位于本章后续使用的期限。按原始阈值认定的发现中，有一半未通过多重检验校正。
#
# 保留下来的模式与跨资产动量的经典研究结果一致：该效应需要较长的回溯期（6–12 个月），并在月度及更长期限上显现。

# %% [markdown] tags=[]
# <a id="a-significant-cell-that-does-not-hold-up-under-a-shift-of-its-label"></a>
#
# ### 一个显著格子未能通过标签平移检验
#
# 扫描中有一个格子需要复核后再采信，即 5 天期限的一日反转。令 $p_t = \log P_t$，用对数价格写出这两个量：
#
# $$\text{rev1d}_t = p_{t-1} - p_t \qquad \text{fwd5d}_t = p_{t+5} - p_t$$
#
# 两者都含有 $-p_t$。第 $t$ 天收盘价中的任何噪声，无论来自较宽的买卖价差、陈旧的成交价还是错误的行情记录，都会以*相同的符号*进入特征和标签。因此，无论是否存在反转，这些噪声都会在两者之间引入正协方差。特征和标签共用了一个端点。
#
# 这一点可以实际检验。将标签窗口的起止日期都推迟一个交易日，使标签变为 $p_{t+6} - p_{t+1}$。持有期仍为五天，特征与标签不再共用端点。
#
# **这项检查能说明什么，又有哪些局限？** 这里*平移*了整个收益窗口，变化不止是去掉了共用价格。从 $p_{t+5} - p_t$ 改为 $p_{t+6} - p_{t+1}$，除了去掉共用的 $p_t$，还剔除了 $t \to t+1$ 这一交易时段，**并加入了 $t+5 \to t+6$ 这一交易时段**。接下来观察到的统计量下降至少有四种可能的解释：
#
# 1. 共用端点的噪声抬高了原统计量。
# 2. 真实效应集中在已被剔除的 $t \to t+1$ 时段。
# 3. 新增的 $t+5 \to t+6$ 时段的收益抵消了其余时段的部分收益。
# 4. 原来的 $t$ 值本来就不大，下降可能源于抽样波动。
#
# **这项检验无法区分这四种解释。** 一次比较同时改变了多个条件，无法据此把结果归因于其中某一项。能确定的只有窗口移动后统计量也发生了变化。
#
# 统计量下降也无法说明信号的可交易性。按本仓库的标签惯例，根据第 $t$ 天收盘价计算的信号在第 $t+1$ 天*开盘*时执行，因此这两种从收盘到收盘计算的标签都不能代表策略实际能获得的收益。要区分上述四种解释，还需要本笔记本未做的测量：为第 $t$ 天另取一个独立价格，例如用买卖报价中点代替最近成交价，以分离端点噪声；对窗口内的收益逐个交易时段进行归因；用开盘到开盘的标签衡量可交易收益。这些都应结合第 16 章的交易执行假设处理。
#
# 这项检查足以支持眼下的判断：**把同样长的五天标签窗口推迟一个交易日，这个格子便不再显著。** 如果结论取决于具体选用哪五个交易日，那么无论上述哪种解释成立，都不宜以它为基础继续建模。应在重新测量后再判断这一结果是否可信，目前的证据不足以断定反转效应不存在。

# %% tags=[]
shared_endpoint = analysis.with_columns(
    # 同样的 5 天跨度，从 t+1 开始计量，与 rev_1d 不共享任何价格
    (pl.col("close").shift(-6).over("symbol") / pl.col("close").shift(-1).over("symbol"))
    .log()
    .alias("fwd_5d_from_t1"),
)

endpoint_rows = []
for label_col, label_desc in [
    ("fwd_5d", "p(t+5) - p(t)   [shares p(t) with the feature]"),
    ("fwd_5d_from_t1", "p(t+6) - p(t+1) [no shared endpoint]"),
]:
    sub = shared_endpoint.drop_nulls(subset=["rev_1d", label_col])
    _, _, ic_series_ep = compute_cross_sectional_ic(sub, "rev_1d", label_col)
    hac_ep = compute_ic_hac_stats(ic_series_ep, label_horizon=5)
    endpoint_rows.append(
        {
            "label": label_desc,
            "mean_ic": f"{hac_ep['mean_ic']:+.4f}",
            "t_hac": f"{hac_ep['t_stat']:+.2f}",
            "p_hac": f"{hac_ep['p_value']:.4f}",
            "n_dates": len(ic_series_ep),
        }
    )

display(pl.DataFrame(endpoint_rows))

# %% [markdown] tags=[]
# 如上表所示，在相同面板和相同五天持有期内，把窗口推后一天以消除共同端点后，一日反转的 t 统计量大致减半，从明确显著变为不显著。
#
# 因此扫描中的短期反转格子未能通过自身的稳健性检查，下面的深入分析把一日反转当作接近零效应的基准，而非需要解释的信号。这并不能证明面板中没有一日反转，也不是对可交易性的结论；这两点均需上面所列的额外测量。**一般规律是：若特征在 $t$ 结束，而标签从 $t$ 开始，两者会共享一个价格，该价格共有的噪声会在特征与标签之间产生协方差，无论真实效应是否存在。这是构造方式的内在性质，不看数据也可证明，也正因此不能反向推理。看到某一格未通过这项检查，无法断定这个机制确实起了作用，只能说明相信它之前必须重新测量。**

# %% [markdown] tags=[]
# <a id="feature-selection-for-diagnostic-deep-dive"></a>
#
# ### 选择深入诊断的特征
#
# 选择两个特征进行机制合理性检查，用来展示不同的初筛结果：
#
# - **12-1 动量**在扫描的 21 天期限上 IC 最大。按 Jegadeesh–Titman 惯例，它跳过最近一个月，以区分动量和短期反转。要问的是：它能否经得起机制检查，还是由混杂因素驱动？
# - **一日反转**在相同期限的 IC 无法与零区分，并在不同 VIX 状态下改变符号。它唯一显著的一格位于五天期限，已经被上方标签平移检查拆解。预期机制检查给出 STOP。更值得关注的是*哪一项*检查能识别问题，因为时间安慰剂和共同驱动对照都不是为了检验特征与标签的构造方式而设计的。

# %% tags=[]
# 选作深入诊断的特征
FEATURES = {
    "mom_12_1": "12-1 Momentum",
    "rev_1d": "1-day Reversal",
}

# %% [markdown] tags=[]
# <a id="mechanism-hypotheses"></a>
#
# ## 机制假设
#
# 在运行诊断前，先陈述各特征假定的因果机制，以便有依据地解读各项检查。
#
# <a id="feature-a-12-1-momentum"></a>
#
# ### 特征 A：12-1 动量
#
# 12-1 动量信号（从 $t-252$ 至 $t-21$ 的收益率）通常归因于投资者行为上的反应不足：市场消化信息较慢，因此过去的赢家继续上涨。另一种解释是，动量只是风险偏好上升或下降这一市场状态的代理变量，并没有包含具有时效性的横截面信息。
#
# ```
#        Volatility Regime (VIX)
#             /        \
#            v          v
#     12-1 Momentum -->?  Forward Return
# ```
#
# <!-- ml4t-zh-fence:e0d594a43b66f969 -->
# **围栏内容（中文对照）**
#
# ```text
#        波动率状态（VIX）
#             /        \
#            v          v
#     12-1 动量 -->?  前瞻收益率
# ```
# <!-- /ml4t-zh-fence -->
#
# <a id="feature-b-1-day-reversal"></a>
#
# ### 特征 B：一日反转
#
# 取一日收益率的相反数。假定的机制是微观结构造成的均值回归：暂时偏离合理水平的价格会在数日内反转。若观察 21 天期限，这一机制应当没有预测能力，因为效应消退得太快。
#
# ```
#       Microstructure Friction
#             |
#             v
#       1-day Return  -->?  21-day Forward Return
# ```
#
# <!-- ml4t-zh-fence:b69bf219306641a2 -->
# **围栏内容（中文对照）**
#
# ```text
#       市场微观结构摩擦
#             |
#             v
#       1 天收益率  -->?  21 天前瞻收益率
# ```
# <!-- /ml4t-zh-fence -->

# %% [markdown] tags=[]
# <a id="why-run-these-checks"></a>
#
# ### 为何做这些检查？
#
# 这些检查只需几分钟，而搭建完整模型流程要花好几章。主要价值在于**尽早发现无效特征**（反转被正确判为 STOP），并**产生可据以行动的诊断**（动量效应集中在哪些状态，会影响第 12 章及以后各章的建模选择）。
#
# **REVISE（修订）是预期结果，并非失败。** 有效市场中的横截面 IC 通常很小，上方扫描的量级很典型，经 HAC 调整的显著性判断又较保守。单个特征很少能干净利落地通过全部三项双变量检查。相比分流标签，*在哪里*和*何时*有效这样的诊断信息更重要。

# %% [markdown] tags=[]
# <a id="baseline-ic-hac-adjusted"></a>
#
# ## 基准 IC（HAC 调整）
#
# 这两个格子的原始 p 值旁边，同时列出它们在全网格 BH 校正后的判定。若只给原始 p 值，就可能像本节以往那样，将扫描中已经判为未通过校正的格子误称为“显著”。
#
# 查表要用特征列名连接，不用显示标签，因为扫描与深入分析对同一特征使用了不同的显示名称。若按标签连接，两个特征之一会悄悄查不到，这恰好是本表要避免的遗漏。
#
# 这里报告两个特征在 21 天期限上按 HAC 推断的 IC，为后续诊断提供基准。

# %% tags=[]
baseline = {}
for feat_col, feat_label in FEATURES.items():
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return"])
    ic, t, series = compute_cross_sectional_ic(sub, feat_col, "forward_return")
    hac = (
        compute_ic_hac_stats(series, label_horizon=LABEL_HORIZON)
        if series
        else {"t_stat": np.nan, "p_value": np.nan}
    )
    baseline[feat_col] = {"ic": ic, "t": t, "series": series, "hac": hac}


def _bh_for(feat_col: str) -> tuple[str, str]:
    # 按特征列而非显示标签连接，原因见上文。
    row = scan_df.filter(
        (pl.col("feature_col") == feat_col) & (pl.col("horizon") == f"{LABEL_HORIZON}d")
    )
    if len(row) == 0:
        raise KeyError(f"{feat_col} at {LABEL_HORIZON}d is not in the scan grid")
    if row["q_bh"][0] is None:
        return "n/a", "n/a"
    return f"{row['q_bh'][0]:.4f}", "yes" if row["sig_bh"][0] else "no"


_bh = {f: _bh_for(f) for f in FEATURES}

print(
    pl.DataFrame(
        {
            "feature": list(FEATURES.values()),
            "mean_ic": [f"{baseline[f]['ic']:.4f}" for f in FEATURES],
            "t_naive": [f"{baseline[f]['t']:.2f}" for f in FEATURES],
            "t_hac": [f"{baseline[f]['hac']['t_stat']:.2f}" for f in FEATURES],
            "p_hac_raw": [f"{baseline[f]['hac']['p_value']:.4f}" for f in FEATURES],
            "q_bh_grid": [_bh[f][0] for f in FEATURES],
            "survives_bh": [_bh[f][1] for f in FEATURES],
        }
    )
)

# %% [markdown] tags=[]
# 12-1 动量的 IC 在全网格最大，在这两个特征中原始 p 值也较小，但它**没有通过全网格 BH 校正**。表中的判定列与前面扫描对该格的判断一致。原始 $p$ 是经过筛选以后才拿出来看的：特征和期限都由扫描择出，因此要计入促成该选择的全部比较，BH 就是所付的代价。无论按何种口径，反转的 IC 均无法与零区分。
#
# 动量的普通 t 统计量高于 HAC t 值，因为前者忽略了 IC 序列的自相关。自相关校正与多重检验校正各有用途，都需要：HAC 扩宽单个检验的区间，BH 则在还有其他多次比较的情况下，设定该检验要越过的门槛。
#
# 这里依然深入分析 12-1 动量，因为本章需要一个实例，它也是本次扫描的最强候选。它代表的是**效应较大但统计显著性临界**的情况。这在股票横截面研究中很常见，用于讲解诊断比选一个毫无疑问的结果更有意义。

# %% [markdown] tags=[]
# <a id="reusable-diagnostic-functions"></a>
#
# ## 可复用的诊断函数
#
# 将各项证伪检验分别写成可复用函数，便于系统地以相同方式检查两个特征。


# %% tags=[]
def run_timing_placebo(
    df: pl.DataFrame,
    feature_col: str,
    outcome_col: str = "forward_return",
    lags: list[int] | None = None,
) -> tuple[pl.DataFrame, str, str]:
    # 中文说明
    # 用越来越长的滞后取得更早的特征值，重新计算 IC。
    #
    # 每个滞后期都作 HAC 调整。将 IC 半衰期作为诊断值报告，而不以单一衰减阈值硬性判断。
    #
    # 返回：(lag_results_df, result_label, interpretation_msg)。
    """Shift the feature backward by increasing lags and recompute IC.

    Uses HAC-adjusted inference at each lag. Reports IC half-life as a
    diagnostic rather than applying a hard decay threshold.

    Returns: (lag_results_df, result_label, interpretation_msg)
    """
    if lags is None:
        lags = [0, 5, 21, 42, 63, 126, 252]

    lag_rows = []
    for lag in lags:
        col_name = f"{feature_col}_lag{lag}"
        lagged = df.with_columns(
            pl.col(feature_col).shift(lag).over("symbol").alias(col_name)
        ).drop_nulls(subset=[col_name])
        ic, _, ic_series = compute_cross_sectional_ic(lagged, col_name, outcome_col)
        hac = (
            compute_ic_hac_stats(ic_series, label_horizon=LABEL_HORIZON)
            if ic_series
            else {"t_stat": np.nan}
        )
        lag_rows.append({"lag": lag, "ic": ic, "t_hac": hac["t_stat"]})

    lag_df = pl.DataFrame(lag_rows)

    # IC 半衰期：|IC| 首次降至滞后 0 时绝对 IC 的 50% 所对应的最小滞后
    ic_0 = lag_df.filter(pl.col("lag") == 0)["ic"][0]
    half_target = abs(ic_0) * 0.5
    half_life = None
    ics = lag_df["ic"].to_list()
    lag_vals = lag_df["lag"].to_list()
    for i in range(1, len(lag_vals)):
        if abs(ics[i]) <= half_target and abs(ics[i - 1]) > half_target:
            frac = (abs(ics[i - 1]) - half_target) / (abs(ics[i - 1]) - abs(ics[i]))
            half_life = lag_vals[i - 1] + frac * (lag_vals[i] - lag_vals[i - 1])
            break

    # 评估：滞后 0 的 IC 是否经 HAC 调整后仍显著，且是否存在有意义的衰减？
    t_0 = lag_df.filter(pl.col("lag") == 0)["t_hac"][0]
    sig_0 = abs(t_0) > 2.0 if not np.isnan(t_0) else False

    # 检查 IC 是否在很远的滞后处上升（>= 42 天，远超相关回溯窗口）。只有上升幅度明显才标记，邻近几个滞后期的噪声波动不算。
    distant = [(lag_vals[i], abs(ics[i])) for i in range(1, len(ics)) if lag_vals[i] >= 42]
    ic_increases = any(abs_ic > abs(ic_0) * 1.5 for _, abs_ic in distant)

    if sig_0 and half_life is not None:
        result = "PASS"
        msg = f"IC half-life ≈ {half_life:.0f}d (HAC t₀={t_0:.1f})"
    elif not sig_0 and abs(ic_0) < 0.005:
        result = "STOP"
        msg = f"No timely signal (IC₀={ic_0:.4f}, HAC t₀={t_0:.1f})"
    elif ic_increases:
        result = "STOP"
        msg = f"IC increases at distant lags (HAC t₀={t_0:.1f})"
    elif half_life is not None:
        result = "CAUTION"
        msg = (
            f"IC decays (half-life ≈ {half_life:.0f}d) but marginal significance (HAC t₀={t_0:.1f})"
        )
    else:
        ic_range = [abs(ic) for ic in ics]
        result = "CAUTION"
        msg = (
            f"IC persists without clear decay; |IC| range "
            f"[{min(ic_range):.4f}, {max(ic_range):.4f}] (HAC t₀={t_0:.1f})"
        )

    return lag_df, result, msg


# %% [markdown] tags=[]
# <a id="shared-driver-check"></a>
#
# ### 共同驱动因素检查
#
# 下面用一个季度的滚动窗口计算秩相关，构成 IC 序列。相邻窗口除一天以外的数据都重叠，因此有效样本量远少于窗口数。对结果序列作 HAC 调整能处理部分依赖，接近临界值的 t 统计量仍需谨慎解读。这里通过共同的外生因素（美国国债收益）与置换对照，检查观察到的特征—结果相关是否可能得到其他解释。


# %% tags=[]
def run_shared_driver_check(
    df: pl.DataFrame,
    feature_col: str,
    baseline_ic: float,
    n_permutations: int = 200,
    seed: int = 42,
) -> tuple[dict, str]:
    # 中文说明
    # 实施共同驱动检查（美国国债）和置换对照。
    #
    # 国债检查使用横截面均值并作 HAC 推断：每个日期先求特征的横截面均值，再将这条逐日平均特征序列与国债前瞻收益求相关。这样无须逐资产作时间序列回归，便能生成一条适合 HAC 调整的 IC 序列。
    #
    # 返回：(metrics_dict, result_label)。
    """Run shared-driver check (Treasury) and permutation control.

    The Treasury check uses a cross-sectional mean approach with HAC inference:
    at each date, compute the cross-sectional mean of the feature, then correlate
    the daily mean-feature series with Treasury forward returns. This avoids
    per-asset time-series regressions and produces a single IC series suitable
    for HAC adjustment.

    Returns: (metrics_dict, result_label)
    """
    # 共同驱动检查：特征的横截面均值与国债前瞻收益率比较
    daily_mean_feat = (
        df.group_by("timestamp")
        .agg(pl.col(feature_col).mean().alias("mean_feature"))
        .sort("timestamp")
    )
    tsy_series = (
        df.select("timestamp", "treasury_fwd_return").unique(subset=["timestamp"]).sort("timestamp")
    )
    shared = daily_mean_feat.join(tsy_series, on="timestamp", how="inner").drop_nulls()

    # 以滚动秩相关构造 IC 序列用于 HAC，窗口重叠的限制见上文。
    feat_arr = shared["mean_feature"].to_numpy()
    tsy_arr = shared["treasury_fwd_return"].to_numpy()
    WINDOW = 63
    tsy_ic_series = []
    for i in range(WINDOW, len(feat_arr)):
        f_w = feat_arr[i - WINDOW : i]
        t_w = tsy_arr[i - WINDOW : i]
        if np.std(f_w) > 1e-10 and np.std(t_w) > 1e-10:
            rho, _ = stats.spearmanr(f_w, t_w)
            if not np.isnan(rho):
                tsy_ic_series.append(rho)

    if tsy_ic_series:
        hac_tsy = compute_ic_hac_stats(tsy_ic_series, label_horizon=LABEL_HORIZON)
        ic_tsy = hac_tsy["mean_ic"]
        t_tsy = hac_tsy["t_stat"]
    else:
        ic_tsy, t_tsy = np.nan, np.nan
    tsy_pass = abs(t_tsy) < 2.0 if not np.isnan(t_tsy) else True

    # 置换对照：按标签期限作分块置换。
    null_ics, perm_p, perm_resolution = block_permutation_null(
        df, feature_col, baseline_ic, seed=seed, n_permutations=n_permutations
    )
    perm_signal = perm_p < 0.05

    metrics = {
        "ic_treasury": ic_tsy,
        "t_treasury": t_tsy,
        "tsy_pass": tsy_pass,
        "perm_p": perm_p,
        "perm_resolution": perm_resolution,
        "perm_signal": perm_signal,
        "null_std": float(np.std(null_ics)),
        "n_rolling_windows": len(tsy_ic_series),
        "n_permutations": len(null_ics),
    }

    # 这项检查只由国债对照决定。置换对照另列在旁，刻意不参与判定，见上文。
    #
    # 因此这里的 PASS 只表示“未由国债这一驱动因素解释”。没有信号的特征也符合这个条件，却不能从中获知有用信息。应结合旁边的置换 p 值阅读，两项单看都不充分。
    result = "PASS" if tsy_pass else "STOP"

    return metrics, result


# %% [markdown] tags=[]
# 共同驱动检查的结论针对共同驱动因素，因此只有国债对照能决定这一项。置换对照回答的是另一个问题：*究竟有没有信号？* 所以应并列报告，但不纳入本项决策。此函数的旧版本如此说明，却依然以置换结果为通过条件，将本来没有信号可受混杂的特征错误地判为受到共同驱动混杂。

# %% [markdown] tags=[]
# <a id="regime-heterogeneity"></a>
#
# ### 市场状态异质性
#
# 按 VIX 状态分组，检验信号效果是否随市场状态改变。


# %% tags=[]
def run_regime_heterogeneity(
    df: pl.DataFrame,
    feature_col: str,
    outcome_col: str = "forward_return",
    vix_low: float = 15,
    vix_high: float = 22,
) -> tuple[list[dict], str, str]:
    # 中文说明
    # 按 VIX 状态分组，评估 IC 的异质性。
    #
    # 这是一项异质性诊断，检验特征与结果的关联是否因市场状态而异，不能区分混杂与真实的效应修饰。
    #
    # 各组分别用 HAC 调整作推断。决策规则：
    # - PASS：IC 符号一致，幅度变化不足 2 倍。
    # - CAUTION：符号稳定但幅度变化超过 2 倍；或符号翻转，但相反符号组未达显著（HAC |t| < 2）。
    # - STOP：符号翻转，且相反符号组显著，同时无条件 IC ≈ 0。
    #
    # 返回：(regime_results, result_label, interpretation_msg)。
    """Partition by VIX regime and assess IC heterogeneity.

    This is a heterogeneity diagnostic, not a confounding test. It checks
    whether the feature-outcome association varies across market states. It
    cannot distinguish confounding from genuine effect modification.

    Uses HAC-adjusted inference at each partition. Decision logic:
    - PASS: IC maintains sign, magnitude varies < 2x
    - CAUTION: sign stable but magnitude varies >2x; OR sign flips but
      opposite-sign partition not significant (HAC |t| < 2)
    - STOP: sign flips with significant opposite AND unconditional IC ≈ 0

    Returns: (regime_results, result_label, interpretation_msg)
    """
    partitions = [
        ("Low VIX", df.filter(pl.col("vixcls") < vix_low)),
        ("Mid VIX", df.filter((pl.col("vixcls") >= vix_low) & (pl.col("vixcls") <= vix_high))),
        ("High VIX", df.filter(pl.col("vixcls") > vix_high)),
    ]

    # 无条件 IC，使用 HAC 调整
    ic_unc, _, ic_series_unc = compute_cross_sectional_ic(df, feature_col, outcome_col)
    hac_unc = (
        compute_ic_hac_stats(ic_series_unc, label_horizon=LABEL_HORIZON)
        if ic_series_unc
        else {"t_stat": np.nan}
    )
    unc_sign = np.sign(ic_unc) if ic_unc != 0 else 0
    unc_sig = abs(hac_unc["t_stat"]) > 2.0 if not np.isnan(hac_unc["t_stat"]) else False

    regime_results = []
    for name, partition_df in partitions:
        ic, _, ic_series = compute_cross_sectional_ic(partition_df, feature_col, outcome_col)
        hac = (
            compute_ic_hac_stats(ic_series, label_horizon=LABEL_HORIZON)
            if ic_series
            else {"t_stat": np.nan}
        )
        regime_results.append(
            {"regime": name, "ic": ic, "t_hac": hac["t_stat"], "n": len(partition_df)}
        )

    # 结合 HAC 显著性评估符号是否稳定
    valid = [r for r in regime_results if not np.isnan(r["ic"])]
    has_significant_opposite = False
    has_nonsig_opposite = False

    for r in valid:
        if r["ic"] != 0 and np.sign(r["ic"]) != unc_sign:
            if not np.isnan(r["t_hac"]) and abs(r["t_hac"]) > 2.0:
                has_significant_opposite = True
            else:
                has_nonsig_opposite = True

    signs = [np.sign(r["ic"]) for r in valid if r["ic"] != 0]
    all_same_sign = len(set(signs)) <= 1 if signs else False

    if all_same_sign:
        ic_vals = [abs(r["ic"]) for r in valid if r["ic"] != 0]
        magnitude_ratio = (
            max(ic_vals) / min(ic_vals) if ic_vals and min(ic_vals) > 1e-6 else float("inf")
        )
        if magnitude_ratio < 2.0:
            result = "PASS"
            msg = "IC maintains sign and magnitude across VIX regimes"
        else:
            result = "CAUTION"
            msg = f"IC sign stable but magnitude varies {magnitude_ratio:.1f}x"
    elif has_significant_opposite and not unc_sig:
        result = "STOP"
        msg = "IC flips sign (HAC sig.) and unconditional IC ≈ 0 - aggregation artifact"
    elif has_significant_opposite and unc_sig:
        result = "CAUTION"
        msg = "IC flips sign (HAC sig.) but unconditional IC is itself significant"
    else:
        result = "CAUTION"
        msg = "IC changes sign in one regime but not significantly (HAC)"

    return regime_results, result, msg


# %% [markdown] tags=[]
# <a id="run-all-checks-on-both-features"></a>
#
# ## 对两个特征实施全部检查
#
# 分别对 12-1 动量和一日反转实施各项合理性检查，汇集结果以便生成对比评分卡。所有 t 统计量均使用 Newey–West（HAC）标准误，以考虑重叠 IC 序列的序列依赖。

# %% [markdown] tags=[]
# <a id="timing-placebo"></a>
#
# ### 时间安慰剂检验
#
# 回溯长度为 $L$ 的滚动窗口特征在平移 $\Delta$ 后，与原特征仍共享约 $(L - \Delta)/L$ 的输入数据，因此 IC 的持续性有一个由机械重叠造成的下限。我们将 IC 与滞后的关系作为**诊断**，询问信息变旧时 IC 如何表现，而不硬性规定衰减阈值。对超过回溯窗口的滞后应给予更大权重。
#
# 12-1 动量的回溯期约为 231 个交易日，这里将滞后网格拉到 252 天，让最远的滞后完全超出回溯窗口。

# %% tags=[]
timing = {}

# 12-1 动量：因回溯期较长（约 231 天）而扩展滞后网格
lag_df, result, msg = run_timing_placebo(
    analysis.drop_nulls(subset=["mom_12_1", "forward_return"]),
    "mom_12_1",
    lags=[0, 5, 21, 42, 63, 126, 252],
)
timing["mom_12_1"] = {"lag_df": lag_df, "result": result, "msg": msg}
print(f"{FEATURES['mom_12_1']}: {result} - {msg}")

# 一日反转：因回溯期很短（1 天）而采用更细的滞后网格
lag_df, result, msg = run_timing_placebo(
    analysis.drop_nulls(subset=["rev_1d", "forward_return"]),
    "rev_1d",
    lags=[0, 1, 2, 5, 10, 21],
)
timing["rev_1d"] = {"lag_df": lag_df, "result": result, "msg": msg}
print(f"{FEATURES['rev_1d']}: {result} - {msg}")

# %% tags=[]
# 并排展示两个特征的时间安慰剂结果
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["(a) 12-1 Momentum", "(b) 1-day Reversal"],
    shared_yaxes=True,
)

for i, feat_col in enumerate(FEATURES):
    lag_df = timing[feat_col]["lag_df"]
    fig.add_trace(
        go.Bar(
            x=[f"+{lag}d" for lag in lag_df["lag"].to_list()],
            y=lag_df["ic"].to_list(),
            marker_color=COLORS["blue"],
            showlegend=False,
        ),
        row=1,
        col=i + 1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=i + 1)

# 显示文字：两个特征的平均 IC 如何随特征信息变旧而变化
fig.update_layout(
    height=350,
    title="Mean IC against how stale the feature is, for two features",
)
# 显示文字：平均 IC
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
# 显示文字：特征滞后期
fig.update_xaxes(title_text="Feature Lag", row=1, col=1)
fig.update_xaxes(title_text="Feature Lag", row=1, col=2)
# 显示文字：两幅柱状图共用 IC 纵轴，展示人为将特征推迟使用后其平均 IC 的变化。左边的 12-1 动量从滞后零到 252 天均有较高的柱；零滞后最高，其余约为最高柱的三分之二到十分之九，没有清楚的下降趋势。右边的一日反转在所有滞后上柱都极短，包括滞后零，几乎无法与表示零的虚线区分。
show_plotly_with_alt(
    fig,
    alt=(
        "Two bar panels sharing a vertical IC axis, showing what happens to each "
        "feature's mean IC as the feature is deliberately made stale. The left panel, "
        "12-1 momentum, has tall bars at every lag from zero out to 252 days: the tallest "
        "is at lag zero, and the rest sit between about two thirds and nine tenths of it "
        "with no clear downward trend. The right panel, one-day reversal, has bars so "
        "short they are barely distinguishable from the dashed zero line at every lag, "
        "including lag zero."
    ),
)

# %% [markdown] tags=[]
# 图中 12-1 动量在滞后 0 时 IC 最强，直到最长测试滞后也只是逐步减弱。持续性有一部分是机械产生的：特征回溯约一年，平移后仍与原特征共享许多输入。关键诊断是 IC 的峰值在滞后 0，即最新版本信息最多；即使完全陈旧的版本（滞后 252 天，已超过回溯期）也保留些许预测能力。反转在所有滞后处 IC 均接近零，没有具有时效性的信息可以衰减。

# %% [markdown] tags=[]
# <a id="shared-driver-check-results"></a>
#
# ### 共同驱动因素检查结果
#
# 检验每个特征的横截面均值是否预测美国国债 ETF（IEF）的 21 天前瞻收益率。对于 12-1 动量，风险偏好变化引发的国债联动是合理的可能性。因此若发现非零国债 IC，意味着应关注共同驱动，而非严格证伪原机制。

# %% tags=[]
n_perms = N_PERMUTATIONS

nc = {}
for feat_col in FEATURES:
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return", "treasury_fwd_return"])
    metrics, result = run_shared_driver_check(
        sub, feat_col, baseline[feat_col]["ic"], n_permutations=n_perms
    )
    nc[feat_col] = {"metrics": metrics, "result": result}
    m = metrics
    # 显示文字：`{FEATURES[feat_col]}`：`{result}`
    #   国债 IC=`{m['ic_treasury']:.4f}`（HAC t=`{m['t_treasury']:.2f}`）
    #   分块置换 p=`{m['perm_p']:.4f}`（B=`{m['n_permutations']}`，可分辨的最小 p=`{m['perm_resolution']:.4f}`，零分布标准差=`{m['null_std']:.4f}`）
    print(
        f"{FEATURES[feat_col]}: {result}\n"
        f"  Treasury IC={m['ic_treasury']:.4f} (HAC t={m['t_treasury']:.2f})\n"
        f"  Block-permutation p={m['perm_p']:.4f} "
        f"(B={m['n_permutations']}, finest resolvable p={m['perm_resolution']:.4f}, "
        f"null sd={m['null_std']:.4f})"
    )

# %% [markdown] tags=[]
# 这一行的判定依据是**国债**列，也只有这一列。两个特征的横截面均值都不能预测国债前瞻收益，因此都没有显示出本检查针对的共同驱动混杂。
#
# 置换列并列展示，但不决定这一项，因为它回答的是*这里究竟有没有信号*，时间检查也已报告了相关信息。若将其作为共同驱动检查的门槛，便会把“没有东西可受混杂”错误标为“存在混杂”。
#
# 置换列有两点需要解读。第一，p 值按 $(r+1)/(B+1)$ 计算，旁边同时列出 $B$ 次置换所能分辨的最小值。置换 p 值永远不会严格等于零，因为实际配对本身就是原假设下的一种可能排列。第二，零分布按标签期限作**分块**置换，其宽度反映数据本身的持续性。若在每日内部独立打乱，零分布将窄得多，几乎什么都能检出显著。`05_signal_evaluation` 已在其面板上量化了这个差距。

# %% [markdown] tags=[]
# <a id="regime-heterogeneity-vix-regimes"></a>
#
# ### 市场状态异质性（按 VIX 分组）
#
# 只有在相反符号的分组满足 HAC $|t| > 2$，**并且**无条件 IC 本身不显著时，翻转符号才判为 STOP。在统计功效较低的子样本中，符号相反但幅度很小的 IC 可能只是噪声，未必是真实的异质性。这里事先声明该判据属于预设的研究设计。

# %% [markdown] tags=[]
# 下面按三分位划分状态。改用中位数二分或四分位，定性解读相同，因为诊断关注符号是否稳定，而非具体分界点。

# %% tags=[]
VIX_LOW_THRESHOLD = 15
VIX_HIGH_THRESHOLD = 22

cond = {}
for feat_col in FEATURES:
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return"])
    regime_results, result, msg = run_regime_heterogeneity(
        sub, feat_col, vix_low=VIX_LOW_THRESHOLD, vix_high=VIX_HIGH_THRESHOLD
    )
    cond[feat_col] = {"regimes": regime_results, "result": result, "msg": msg}
    print(f"\n{FEATURES[feat_col]}: {result} - {msg}")
    for r in regime_results:
        # 显示文字：`{r['regime']:10s}`：状态 IC=`{r['ic']:+.4f}`（HAC t=`{r['t_hac']:+.2f}`，n=`{r['n']:,}`）
        print(f"  {r['regime']:10s}: IC={r['ic']:+.4f} (HAC t={r['t_hac']:+.2f}, n={r['n']:,})")

# %% tags=[]
# 并排展示分状态结果
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["(a) 12-1 Momentum", "(b) 1-day Reversal"],
    shared_yaxes=True,
)

for i, feat_col in enumerate(FEATURES):
    regimes = cond[feat_col]["regimes"]
    ic_unc = baseline[feat_col]["ic"]
    x_labels = [r["regime"] for r in regimes] + ["Unconditional"]
    y_values = [r["ic"] for r in regimes] + [ic_unc]
    colors = [COLORS["blue"]] * len(regimes) + [COLORS["amber"]]

    fig.add_trace(
        go.Bar(x=x_labels, y=y_values, marker_color=colors, showlegend=False),
        row=1,
        col=i + 1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=i + 1)

# 显示文字：两个特征在不同波动率状态下的平均 IC
fig.update_layout(
    height=350,
    title="Mean IC by volatility regime, for two features",
)
# 显示文字：平均 IC
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
# 显示文字：两幅柱状图共用 IC 纵轴，分别展示一个特征在低、中、高波动三分位组中的平均 IC，旁边以琥珀色给出无条件 IC。12-1 动量的柱从低波动到高波动迅速下降，低波动柱约为高波动柱的五倍，无条件值落在低波动和中波动之间。一日反转呈相反模式，并跨过零线：低波动柱在轴下，中波动柱略正，高波动柱最高；无条件柱几乎看不见。
show_plotly_with_alt(
    fig,
    alt=(
        "Two bar panels sharing a vertical IC axis, each showing a feature's mean IC in "
        "the low, middle and high volatility terciles, with the unconditional IC beside "
        "them in amber. For 12-1 momentum the bars fall steeply from low to high "
        "volatility, the low-volatility bar standing about five times the "
        "high-volatility one, and the unconditional bar sits between the low and middle "
        "values. For one-day reversal the pattern runs the other way and crosses zero: "
        "the low-volatility bar hangs below the axis, the middle one is slightly "
        "positive, the high-volatility one is the tallest of the three, and the "
        "unconditional bar is almost invisible."
    ),
)

# %% [markdown] tags=[]
# 两幅子图以相反的方向未能通过同一个稳定性检查。动量的无条件 IC 对表现很不相同的状态取平均，因此低估了平静市场中的效果，高估了动荡市场中的效果。反转的无条件 IC 接近零，并非特征毫无反应，而是 IC 在不同状态下反号、两侧彼此抵消。两种情况下，总体 IC 都受混合不同状态的影响；用汇总样本训练，就相当于要求模型用一个系数拟合两种关系。

# %% [markdown] tags=[]
# <a id="publication-figure-artifact"></a>
#
# ### 供出版图使用的数据文件
#
# 书中评分卡图读取这个紧凑的数据文件，改变格式时无须重新准备 ETF/VIX 数据或重跑置换检查。

# %% tags=[]
FIGURE_7_10_LAGS = [0, 1, 5, 21, 63, 126, 252]
FIGURE_7_10_FEATURES = {"mom_12_1": "12-1 Momentum", "rev_1d": "1-day Reversal"}


def _figure_7_10_timing(df: pl.DataFrame, feature_col: str) -> np.ndarray:
    # shift().over("symbol") 对行序敏感，应先在各证券内部按时间排序，使滞后值与正确的较早记录对齐。
    df = df.sort(["symbol", "timestamp"])
    lag_ics = []
    for lag in FIGURE_7_10_LAGS:
        shifted = df.with_columns(
            pl.col(feature_col).shift(lag).over("symbol").alias("_shifted")
        ).drop_nulls(subset=["_shifted", "forward_return"])
        lag_ics.append(compute_cross_sectional_ic(shifted, "_shifted", "forward_return")[0])
    return np.array(lag_ics)


def _figure_7_10_regime(df: pl.DataFrame, feature_col: str) -> np.ndarray:
    regimes = [
        df.filter(pl.col("vixcls") < VIX_LOW_THRESHOLD),
        df.filter(
            (pl.col("vixcls") >= VIX_LOW_THRESHOLD) & (pl.col("vixcls") <= VIX_HIGH_THRESHOLD)
        ),
        df.filter(pl.col("vixcls") > VIX_HIGH_THRESHOLD),
    ]
    return np.array(
        [compute_cross_sectional_ic(regime, feature_col, "forward_return")[0] for regime in regimes]
    )


def _figure_7_10_permutation(
    df: pl.DataFrame, feature_col: str, baseline_ic: float
) -> tuple[np.ndarray, float, float]:
    # 与上面的共同驱动检查采用相同的零分布，理由见正文。
    return block_permutation_null(
        df, feature_col, baseline_ic, seed=SEED, n_permutations=N_PERMUTATIONS
    )


def write_figure_7_10_artifact() -> Path:
    artifact_data: dict[str, np.ndarray | float] = {"common_lags": np.array(FIGURE_7_10_LAGS)}
    for feature_col in FIGURE_7_10_FEATURES:
        sub = analysis.drop_nulls(subset=[feature_col, "forward_return", "vixcls"])
        baseline_ic = compute_cross_sectional_ic(sub, feature_col, "forward_return")[0]
        perm_ics, perm_p, perm_resolution = _figure_7_10_permutation(sub, feature_col, baseline_ic)
        artifact_data[f"baseline__{feature_col}"] = baseline_ic
        artifact_data[f"timing__{feature_col}"] = _figure_7_10_timing(sub, feature_col)
        artifact_data[f"regime__{feature_col}"] = _figure_7_10_regime(sub, feature_col)
        artifact_data[f"perm__{feature_col}"] = perm_ics
        artifact_data[f"perm_p__{feature_col}"] = perm_p
        # 同时记录 p 值及其下限；图注若只写 p 值，就无法看出那是真正测出的水平，还是 B 次置换所能表示的最小数值。
        artifact_data[f"perm_resolution__{feature_col}"] = perm_resolution
        # 显示文字：`{feature_col}`：置换 p=`{perm_p:.4f}`（B=`{N_PERMUTATIONS}`，可分辨的最小 p=`{perm_resolution:.4f}`）
        print(
            f"  {feature_col}: permutation p={perm_p:.4f} "
            f"(B={N_PERMUTATIONS}, finest resolvable p={perm_resolution:.4f})"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT_DIR / "figure_7_10_inputs.npz"
    np.savez(artifact, **artifact_data)
    return artifact


figure_7_10_artifact = write_figure_7_10_artifact()
# 显示文字：已写入出版图数据文件：`{figure_7_10_artifact}`
print(f"Wrote publication figure artifact: {figure_7_10_artifact}")

# %% [markdown] tags=[]
# 12-1 动量在三个 VIX 状态下的 IC 均为正，但最平静与最动荡状态之间相差数倍，且只有平静状态下的估计显著，数值见上方。这与文献广泛记录的“动量崩溃”一致：动量策略在高波动环境中遭遇损失（Daniel 和 Moskowitz，2016）。符号在各状态间稳定，因此判为 CAUTION，提示留意效应大小变化，而未判为 STOP。
#
# 反转则存在显著的符号翻转：低 VIX 状态的 IC 为负，高 VIX 状态为正，两个方向各自的 t 统计量绝对值均超过二。两侧抵消，使无条件 IC 接近零。这是典型的聚合伪象——同一特征在不同波动状态下编码相反的信息，因此判为 STOP。
#
# **重要**：这项检查不能区分混杂与真实的效应修饰。如果一个特征的 IC 随状态改变，可能是受到混杂影响，*也可能*是同一机制在不同状态下以不同方式起作用。第 15 章会介绍用于区分这些情况的多变量敏感性分析。

# %% [markdown] tags=[]
# <a id="collider-bias-a-synthetic-demonstration"></a>
#
# ## 碰撞变量偏差：合成示例
#
# 这个模拟安排在三项主检查之后，因为目的不同：它用来讲解第 2 节中的 DAG 概念，不是诊断某个具体特征。如果希望先巩固 DAG 术语，也可以先读这一节再运行前面的各项检查。
#
# 正文将**碰撞变量偏差**定义为：以特征和标签的共同*结果*为条件，会人为制造两者之间的关联。下面通过简短模拟让这个概念更具体。
#
# **设置**：动量（$X$）与前瞻收益率（$Y$）彼此独立。基金资金流（$Z$）是两者的函数：$Z = \beta_1 X + \beta_2 Y + \varepsilon$。由于 $Z$ 是碰撞变量，对它施加条件会打开 $X$ 与 $Y$ 之间的路径。

# %% tags=[]
# 碰撞变量偏差模拟
rng_collider = np.random.default_rng(123)
n_obs = 5000

# X（动量）与 Y（前瞻收益率）独立
X = rng_collider.standard_normal(n_obs)
Y = rng_collider.standard_normal(n_obs)

# Z（基金资金流）是两者的共同结果
Z = 0.5 * X + 0.5 * Y + rng_collider.standard_normal(n_obs) * 0.5

# 无条件相关系数应约为 0
rho_uncond, _ = stats.spearmanr(X, Y)

# 以 Z 高于中位数为条件（只选资金流入较高的基金），会产生伪相关
high_Z = np.median(Z) < Z
rho_cond, _ = stats.spearmanr(X[high_Z], Y[high_Z])

print(
    pl.DataFrame(
        {
            "condition": ["Unconditional", "Conditional on Z > median"],
            "spearman_rho": [f"{rho_uncond:.4f}", f"{rho_cond:.4f}"],
            "interpretation": [
                "X and Y are independent (as generated)",
                "Spurious negative correlation - collider bias",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 以高资金流入（碰撞变量）为条件，会在动量与收益率之间引入负相关：在高资金流基金中，动量越强就意味着收益越弱，反之亦然。这是条件筛选造成的假象，并非真实效应。实际教训是，不要以一个同时*由特征和标签引起*的变量为条件。

# %% [markdown] tags=[]
# <a id="plausibility-scorecard"></a>
#
# ## 机制合理性评分卡
#
# 汇总为双特征评分卡，对应 §7.3 的继续、修订或停止框架。

# %% tags=[]
# 为两个特征构建评分卡
scorecard_rows = []
for feat_col, feat_label in FEATURES.items():
    nc_m = nc[feat_col]["metrics"]
    cond_regimes = cond[feat_col]["regimes"]
    t_lag = timing[feat_col]["lag_df"]
    ic_0 = t_lag.filter(pl.col("lag") == 0)["ic"][0]

    # IC 衰减：找出网格中的最后一个滞后期，计算百分比衰减
    last_lag = t_lag["lag"].max()
    ic_last = t_lag.filter(pl.col("lag") == last_lag)["ic"][0]
    decay = ((ic_0 - ic_last) / abs(ic_0) * 100) if ic_0 != 0 else 0

    scorecard_rows.append(
        {
            "feature": feat_label,
            "timing": timing[feat_col]["result"],
            "timing_detail": f"IC decay {decay:.0f}% at {last_lag}d",
            "shared_driver": nc[feat_col]["result"],
            "sd_detail": f"Tsy HAC t={nc_m['t_treasury']:.1f}, perm p={nc_m['perm_p']:.3f}",
            "regime": cond[feat_col]["result"],
            "regime_detail": ", ".join(f"{r['regime']}: {r['ic']:+.4f}" for r in cond_regimes),
        }
    )

scorecard = pl.DataFrame(scorecard_rows)
# 显示文字：标签：21 天前瞻收益率 | 证券池：ETF | N=`{len(analysis):,}`
print(f"Label: 21-day forward return | Universe: ETFs | N={len(analysis):,}")
display(scorecard.select("feature", "timing", "shared_driver", "regime"))

# %% tags=[]
# 初筛决策
for feat_col, feat_label in FEATURES.items():
    results = [timing[feat_col]["result"], nc[feat_col]["result"], cond[feat_col]["result"]]
    n_pass = sum(r == "PASS" for r in results)
    n_stop = sum(r == "STOP" for r in results)

    if n_stop > 0:
        decision = "STOP"
    elif n_pass == 3:
        decision = "PROCEED"
    else:
        decision = "REVISE"

    # 显示文字：`{feat_label}`：`{decision}`（通过 `{n_pass}`/3 项，检查结果=`{results}`）
    print(f"{feat_label}: {decision} ({n_pass}/3 passed, checks={results})")

# %% [markdown] tags=[]
# **解读**：12-1 动量判为 REVISE 或 PROCEED。它包含有时效性的横截面信息（时序检查），这些信息也没有预测到与之无关的国债持有期回报（共同驱动检查）。市场状态异质性检查显示，动量效应在 VIX 较高的市场中减弱。这一发现为后续章节按市场状态建模提供了依据。
#
# 一日反转判为 STOP。在 21 天预测期限上没有信号，没有哪个市场状态产生显著的 IC，而且观测到的 IC 与置换零分布无法区分。该框架正确地剔除了一个没有预测力的候选特征。（译注：原文此处与前文的分状态结果不一致。前文报告，一日反转在低 VIX 状态下的 IC 显著为负，在高 VIX 状态下显著为正，两者抵消后，无条件 IC 接近零。）
#
# 这两个例子说明了初筛的价值。跳过这些检查，研究者可能会花上几章的篇幅，在不合适的预测期限上为反转特征建模。第 4 节的扫描和这里的机制检查将研究精力引向真正具有横截面预测力的特征。

# %% [markdown] tags=[]
# <a id="event-time-alignment-concept-only"></a>
#
# ## 按事件时间对齐（仅说明概念）
#
# §7.5 的第四项检查要求特征由特定事件产生，例如业绩意外或 FOMC 公告。动量和反转都不是事件驱动的，这里不适用。第 8 章用基本面特征演示事件时间对齐，第 9 章则用市场状态转换演示。
#
# 基本思路是：对于由事件机制驱动的特征，IC 应集中在该机制预期起效的时间窗口。警示迹象包括：
# - IC 在事件*之前*达到峰值（预期作用或信息泄漏）。
# - 事前和事后 IC 对称（提示混杂，而非因果作用的时间顺序）。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **使特征回溯期与标签期限相匹配。** 第 4 节的扫描显示，在月度预测期限上，长回溯期（126 天及以上）的动量特征中，有些特征的横截面 IC 在多重检验校正前达到统计显著，而短期特征（1 天、5 天）大多是噪声。对整个扫描网格进行校正后，只有最短的 5 天预测期限上仍有显著结果。通过校正的三个单元格中，有一个对应一日反转。随后的机制检查发现，反转信号取决于市场状态，因此将其剔除。选择预测期限是一项建模决策，会影响哪些特征表现出预测力。
#
# 2. **先陈述机制。** 检验前先画出假设的 DAG，识别潜在的混杂变量、中介变量和碰撞变量。
#
# 3. **时序安慰剂检验**用于诊断，不作为决定特征去留的硬性门槛。我们报告 IC 半衰期，并指出，滚动窗口特征在不同滞后期使用的输入数据有重叠，这本身就会使 IC 表现出持续性。应重点考察滞后期超过回溯窗口后 IC 如何衰减。12-1 动量的 IC 在滞后 0 期时最强，直到所检验的最长滞后期都只缓慢减弱。一日反转从一开始就没有可供观察其衰减的信号。
#
# 4. **共同驱动检查**检验特征能否预测按假设机制本不应预测的结果。我们用国债未来收益率作经济对照，用置换检验作统计对照。对照结果的选择取决于特征。对动量而言，市场风险偏好的升降可能使动量与国债收益联动，因此这项检查可用于诊断共同驱动因素，不能作为严格的证伪检验。
#
# 5. **状态异质性**检查揭示 IC 是否随市场状态而变，但无法区分混杂与真实的效应修饰。动量 IC 在各状态下保持同号，但在高 VIX 市场中减弱：平静市场中的 IC 约为动荡市场中的 5 倍，这与“动量崩溃”现象一致。反转特征的 IC 则出现显著的符号翻转。不同状态下符号相反的 IC 相互抵消，使无条件 IC 接近零，这是一种聚合假象。
#
# 6. **没有哪个特征能保证通过所有检查。** 初筛框架根据诊断结果给出不同决策：STOP（放弃）、REVISE（进一步调查）或 PROCEED（继续）。12-1 动量最终判为 REVISE，未获 PROCEED。这是实际研究中可能得到的结果，也为后续章节将市场状态纳入模型提供了依据。一日反转判为 STOP，使研究者得以将精力从在该预测期限上缺乏总体预测力的特征转向其他候选特征。
#
# 7. **双变量检查的局限。** 这些检查每次只检验一个特征。特征工程中最危险的混杂变量往往是模型里的*其他特征*。对于通过初筛的特征，第 15 章提供多变量敏感性分析方法，包括偏 IC 和双重／去偏机器学习。
#
# **接下来**：第 8 章将事件时间对齐应用于基本面特征。第 15 章介绍正式的因果推断工具，包括因果识别、DML 和敏感性分析。
