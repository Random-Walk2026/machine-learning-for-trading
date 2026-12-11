# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="does-any-of-this-predict-anything"></a>
#
# # 这些信号真的能预测收益吗？
#
# **第 10 章：文本特征工程**
# **对应小节**：第 10.5 节
#
# **Docker 镜像**：`ml4t`
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本篇要解决的问题
#
# `07_news_return_signals` 从新闻文本构造了四种信号。本篇要检验其中是否有任何一个能预测收益，使用的是评价因子的常用指标：每日横截面信息系数、其均值与自身波动的比率，以及按信号分组后各组获得的收益。
#
# 有两个容易混淆的问题，最好分开。对齐、滞后和股票池的选择等构造步骤是否正确，是 `07` 的任务，这里不再重复检验。构造出的信号是否包含预测信息，则由本篇回答；在本样本上，答案是否定的。这是研究结果，不能算练习失败。顺序很重要：先构造，再评估，最后做决定。构造出了某个东西，并不等于已经有了做决定的依据。
#
# <a id="what-it-reads-and-writes"></a>
#
# ## 本篇读取和写出什么
#
# 读取笔记本 07 生成的 `10_text_feature_engineering/output/fnspid/news_features.parquet`。数据已包含按滞后规则与可交易日期对齐的远期收益，因此这里无需重算标签，也不会引入上游特征笔记本原先没有的前视信息。写出的结果为信号汇总表、每日 IC 序列和每日多空收益序列。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本篇后，你将能够：
#
# - 计算每日横截面信息系数，并解释为什么计算其 t 统计量时，样本单位是日期，而非每一条股票观测。
# - 将信息比率与自己的研究流程所采用的门槛对照，识别一组小到不宜据以排名的数值。
# - 在分组之前检查信号是否存在并列值，并说明并列值如何影响各组大小和两端分组之间的比较。
# - 如实报告一个未显示预测力的信号，说清楚在什么样本上衡量了什么。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 阅读本章第 10.5 节。
# - 准备好由 `07_news_return_signals.py` 生成的 `news_features.parquet`。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `07_news_return_signals.py`：构造本篇评估的特征。
# - `09_filing_text_signals.py`：对从 10-Q 季报中提取的信号作同样的诊断。
#
# <a id="signals-evaluated"></a>
#
# ## 待评估的信号
#
# | 信号 | 说明 | 预期效果 |
# |--------|-------------|-----------------|
# | weighted_surprise | 新闻意外度 × 情绪方向 | 正向（携带方向性信息） |
# | sentiment_mean | 每日平均情绪 | 正向（看涨情绪 → 正收益） |
# | sentiment_momentum | 情绪相对基准的变化 | 正向（情绪改善） |
# | coverage_count | 文章出现频率 | 方向不确定（关注度效应） |

# %% tags=[]
# 中文说明
# 将笔记本 07 从新闻中提取的信号作为 Alpha 因子进行评估。
"""Evaluate the news-derived signals from notebook 07 as alpha factors."""

import json
from collections.abc import Iterator
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
SEED = 42
MIN_ASSETS_PER_DAY = 5

# %% tags=[]
# 为保证可复现，set_global_seeds 同时设置 Python random、NumPy 和 Torch 的随机种子。
set_global_seeds(SEED)


@dataclass(frozen=True)
class EvalConfig:
    # 中文说明
    # 文本信号评估配置。
    """Configuration for text signal evaluation."""

    horizons: tuple[int, ...] = (1, 5, 20)
    min_assets_per_day: int = 5
    quantiles: int = 5


# 用标准工具生成路径
TEXT_INPUT_DIR = get_output_dir(10, "fnspid")
OUTPUT_DIR = get_output_dir(10, "text_evaluation")
CONFIG = EvalConfig(min_assets_per_day=MIN_ASSETS_PER_DAY)

# %% [markdown] tags=[]
# <a id="1-load-text-features-from-notebook-07"></a>
#
# ## 1. 载入笔记本 07 生成的文本特征
#
# 笔记本 07 生成的数据集已包含：
#
# - 文本信号（weighted_surprise、sentiment_mean 等）。
# - 预先计算的远期收益（fwd_ret_1d、fwd_ret_5d、fwd_ret_20d）。
# - 防止前视偏差的时间处理（以 1 天滞后让信号对齐随后的收益）。
#
# 这里直接沿用笔记本 07 约定的数据格式，无需重新计算标签。

# %% tags=[]
# 载入从文本中提取的特征
text_features_path = TEXT_INPUT_DIR / "news_features.parquet"

if not text_features_path.exists():
    raise FileNotFoundError(
        f"Missing input: {text_features_path}\n\n"
        "Run notebook 07 first to generate this dataset:\n"
        "  uv run python 10_text_feature_engineering/07_news_return_signals.py"
    )

text_features = pl.read_parquet(text_features_path)

if len(text_features) == 0:
    raise ValueError(
        f"Empty dataset: {text_features_path}\nNotebook 07 ran but produced no usable rows."
    )

# 显示文字：已载入 `{len(text_features):,}` 个观测值
print(f"Loaded {len(text_features):,} observations")
print(f"Columns: {text_features.columns}")


# %% tags=[]
# 将笔记本 07 的表结构转换为统一格式


def normalize_schema(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将笔记本 07 生成的表结构转换为评估使用的标准结构。
    #
    # 标准格式要求：
    # - symbol：str 类型，标识实体。
    # - timestamp：pl.Date 类型，表示可交易日期。
    # - 远期收益列：fwd_ret_1d、fwd_ret_5d、fwd_ret_20d。
    """
    Normalize the schema produced by notebook 07 to a canonical evaluation schema.

    Canonical requirements:
    - symbol: str (entity identifier)
    - timestamp: pl.Date (tradable date)
    - forward returns: fwd_ret_1d, fwd_ret_5d, fwd_ret_20d
    """
    # 将实体标识列统一为 'symbol'
    if "symbol" not in df.columns:
        for alt in ("ticker", "asset"):
            if alt in df.columns:
                df = df.rename({alt: "symbol"})
                break
        else:
            raise ValueError("Missing entity column. Expected 'symbol', 'ticker', or 'asset'.")

    # 将时间列统一为 'timestamp'
    if "timestamp" not in df.columns:
        for alt in ("date", "trade_date"):
            if alt in df.columns:
                df = df.rename({alt: "timestamp"})
                break
        else:
            raise ValueError("Missing time column. Expected 'timestamp', 'date', or 'trade_date'.")

    # 在需要时解析日期字符串
    if df["timestamp"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("timestamp").str.to_date().alias("timestamp"))

    # 检查远期收益列是否存在
    required_return_cols = {"fwd_ret_1d", "fwd_ret_5d", "fwd_ret_20d"}
    missing = required_return_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing forward return columns: {sorted(missing)}")

    return df


text_features = normalize_schema(text_features)
# 显示文字：日期范围：`{text_features['timestamp'].min()}` 至 `{text_features['timestamp'].max()}`
print(f"Date range: {text_features['timestamp'].min()} to {text_features['timestamp'].max()}")
# 显示文字：不同资产数：`{text_features['symbol'].n_unique()}`
print(f"Unique assets: {text_features['symbol'].n_unique()}")
text_features.head(10)

# %% [markdown] tags=[]
# <a id="2-define-signal-evaluation-functions"></a>
#
# ## 2. 定义信号评估函数
#
# 我们将计算：
#
# - **每日 IC**：信号与远期收益之间的横截面 Spearman 秩相关系数。
# - **ICIR**：IC 均值 / IC 标准差（衡量信号的一致性）。
# - **t 统计量**：检验平均 IC 的统计显著性。
# - **五分组收益**：按信号值分成五组后各组的平均收益。
# - **多空收益差**：Q5 收益减去 Q1 收益。

# %% tags=[]
# 信号评估工具函数

TEXT_SIGNALS = [
    "weighted_surprise",
    "sentiment_mean",
    "sentiment_momentum",
    "coverage_count",
]

AVAILABLE_SIGNALS = [c for c in TEXT_SIGNALS if c in text_features.columns]
if not AVAILABLE_SIGNALS:
    raise ValueError(
        f"No expected signals found. Expected one of: {TEXT_SIGNALS}. Have: {text_features.columns}"
    )

# 显示文字：待评估信号：`{AVAILABLE_SIGNALS}`
print(f"Signals to evaluate: {AVAILABLE_SIGNALS}")

RET_COL_BY_HORIZON = {1: "fwd_ret_1d", 5: "fwd_ret_5d", 20: "fwd_ret_20d"}
# CONFIG.horizons 与本字典分别定义，下方循环对 CONFIG.horizons 中的每个 h 读取 RET_COL_BY_HORIZON[h]。若只在配置中添加预测期限、忘记添加对应列，几个单元之后才会触发 KeyError。
missing_horizons = [h for h in CONFIG.horizons if h not in RET_COL_BY_HORIZON]
if missing_horizons:
    raise ValueError(
        f"No forward-return column for horizon(s) {missing_horizons}. "
        f"CONFIG.horizons={CONFIG.horizons}, columns declared for {sorted(RET_COL_BY_HORIZON)}."
    )

# %% [markdown] tags=[]
# <a id="date-grouping-utility"></a>
#
# ### 按日期分组
#
# 这个辅助函数逐日遍历横截面，用于计算 IC。


# %% tags=[]
def iter_date_groups(df: pl.DataFrame) -> Iterator[pl.DataFrame]:
    # 中文说明
    # 逐个返回日期分组，用于横截面计算。
    """Yield per-date groups for cross-sectional calculations."""
    for _, g in df.partition_by("timestamp", as_dict=True).items():
        yield g


# %% [markdown] tags=[]
# <a id="daily-information-coefficient"></a>
#
# ### 每日信息系数
#
# 计算信号与远期收益之间每日横截面的 Spearman 秩 IC。


# %% tags=[]
def daily_ic(
    df: pl.DataFrame,
    signal_col: str,
    ret_col: str,
    min_assets: int,
) -> pl.DataFrame:
    # 中文说明
    # 计算信号与远期收益之间每日横截面的 Spearman 秩 IC。
    """Compute daily cross-sectional Spearman IC for signal vs forward return."""
    records: list[dict[str, object]] = []
    for g in iter_date_groups(df.select(["timestamp", signal_col, ret_col]).drop_nulls()):
        if len(g) < min_assets:
            continue
        # 若某天信号在横截面上始终取同一个值，秩相关就无法计算。在调用前检查与事后剔除 NaN 等效，还能避免 scipy 对已处理的情况发出警告。
        if g[signal_col].n_unique() < 2 or g[ret_col].n_unique() < 2:
            continue
        ic, _ = spearmanr(g[signal_col].to_numpy(), g[ret_col].to_numpy())
        if np.isnan(ic):
            continue
        records.append({"timestamp": g["timestamp"][0], "ic": float(ic)})
    return pl.DataFrame(records).sort("timestamp")


# %% [markdown] tags=[]
# <a id="ic-summary-statistics"></a>
#
# ### IC 汇总统计
#
# 用每日 IC 序列计算均值、标准差、ICIR 和 t 统计量。


# %% tags=[]
def summarize_ic(ic_df: pl.DataFrame) -> dict[str, float]:
    # 中文说明
    # 用均值、标准差、ICIR 和 t 统计量汇总 IC 序列。
    """Summarize IC series with mean, std, ICIR, and t-stat."""
    if len(ic_df) == 0:
        return {"ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan, "t_stat": np.nan, "n": 0}
    values = ic_df["ic"].to_numpy()
    ic_mean = float(np.mean(values))
    ic_std = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
    icir = float(ic_mean / ic_std) if ic_std and ic_std > 0 else np.nan
    t_stat = float(ic_mean / (ic_std / np.sqrt(len(values)))) if ic_std and ic_std > 0 else np.nan
    return {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir, "t_stat": t_stat, "n": len(values)}


# %% [markdown] tags=[]
# <a id="quintile-long-short-returns"></a>
#
# ### 五分组多空收益
#
# 计算信号每天的多空收益，即最高分位组收益减去最低分位组收益。


# %% tags=[]
def quintile_long_short(
    df: pl.DataFrame,
    signal_col: str,
    ret_col: str,
    quantiles: int,
    min_assets: int,
) -> pl.DataFrame:
    # 中文说明
    # 计算信号每天的多空收益，即最高分位组收益减去最低分位组收益。
    """Compute daily long-short returns (top minus bottom quantile) for a signal."""
    d = df.select(["timestamp", "symbol", signal_col, ret_col]).drop_nulls()

    # 在每个日期内部排名，然后用排名百分位将观测分组。
    d = d.with_columns(
        (
            (pl.col(signal_col).rank(method="average").over("timestamp") - 1)
            / (pl.len().over("timestamp") - 1).clip(lower_bound=1)
        ).alias("rank_pct")
    )

    # 分位组编号为 1 至 Q
    d = d.with_columns(
        ((pl.col("rank_pct") * quantiles).floor().clip(0, quantiles - 1) + 1)
        .cast(pl.Int64)
        .alias("q")
    )

    # 筛除横截面观测数不足的日期
    d = d.join(
        d.group_by("timestamp")
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= min_assets)
        .select(["timestamp"]),
        on="timestamp",
        how="inner",
    )

    qrets = d.group_by(["timestamp", "q"]).agg(pl.col(ret_col).mean().alias("q_ret"))
    wide = qrets.pivot(index="timestamp", on="q", values="q_ret").sort("timestamp")

    top = str(quantiles)
    bottom = "1"
    if top not in wide.columns or bottom not in wide.columns:
        return pl.DataFrame({"timestamp": [], "ls_ret": []})

    return wide.with_columns((pl.col(top) - pl.col(bottom)).alias("ls_ret")).select(
        ["timestamp", "ls_ret"]
    )


# %% [markdown] tags=[]
# <a id="3-evaluate-signals-against-forward-returns"></a>
#
# ## 3. 对照远期收益评估信号

# %% tags=[]
# 对全部信号和预测期限运行评估
summary_rows: list[dict[str, object]] = []
daily_ic_rows: list[pl.DataFrame] = []
daily_ls_rows: list[pl.DataFrame] = []

for signal in AVAILABLE_SIGNALS:
    for h in CONFIG.horizons:
        ret_col = RET_COL_BY_HORIZON[h]
        ic_df = daily_ic(text_features, signal, ret_col, CONFIG.min_assets_per_day)
        ic_summary = summarize_ic(ic_df)
        summary_rows.append(
            {
                "signal": signal,
                "horizon_days": h,
                **ic_summary,
            }
        )
        daily_ic_rows.append(
            ic_df.with_columns(pl.lit(signal).alias("signal"), pl.lit(h).alias("horizon_days"))
        )

        ls_df = quintile_long_short(
            text_features, signal, ret_col, CONFIG.quantiles, CONFIG.min_assets_per_day
        )
        daily_ls_rows.append(
            ls_df.with_columns(pl.lit(signal).alias("signal"), pl.lit(h).alias("horizon_days"))
        )

summary_df = pl.DataFrame(summary_rows).sort(["horizon_days", "icir"], descending=[False, True])

print("\n" + "=" * 80)
print("TEXT SIGNAL EVALUATION SUMMARY")
print("=" * 80)
print(summary_df)

# %% [markdown] tags=[]
# <a id="4-visualization-ic-and-long-short-analysis"></a>
#
# ## 4. 图形分析：IC 与多空收益

# %% tags=[]
# 核心信号的 IC 时间序列（weighted_surprise，1 天期限）
KEY_SIGNAL = "weighted_surprise"
KEY_HORIZON = 1
# 下方的三张图和分组表均以此常量索引 RET_COL_BY_HORIZON。常量在此处定义，对应列在笔记本开头定义，两者只靠这行代码保持一致。
assert KEY_HORIZON in RET_COL_BY_HORIZON, (
    f"KEY_HORIZON={KEY_HORIZON} has no forward-return column; "
    f"declared horizons are {sorted(RET_COL_BY_HORIZON)}"
)

if KEY_SIGNAL in AVAILABLE_SIGNALS:
    ic_df = daily_ic(
        text_features, KEY_SIGNAL, RET_COL_BY_HORIZON[KEY_HORIZON], CONFIG.min_assets_per_day
    )

    if len(ic_df) > 10:
        ic_vals = ic_df["ic"].to_numpy()
        ic_mean = np.mean(ic_vals)
        ic_std = np.std(ic_vals, ddof=1)

        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

        axes[0].plot(ic_df["timestamp"], ic_vals, alpha=0.8, linewidth=0.5, color=COLORS["blue"])
        axes[0].axhline(0, color=COLORS["neutral"], linewidth=0.5)
        # 显示文字：均值
        axes[0].axhline(ic_mean, color=COLORS["amber"], linestyle="--", label="Mean")
        # 显示文字：均值上下各一个标准差
        axes[0].fill_between(
            ic_df["timestamp"],
            ic_mean - ic_std,
            ic_mean + ic_std,
            alpha=0.2,
            color=COLORS["amber"],
            label="Mean plus and minus one standard deviation",
        )
        axes[0].set_xlabel("Session")
        # 显示文字：信息系数
        axes[0].set_ylabel("Information coefficient")
        # 显示文字：每日横截面 IC：`{KEY_SIGNAL}`，期限为 `{KEY_HORIZON}` 天
        axes[0].set_title(f"Daily cross-sectional IC, {KEY_SIGNAL} at {KEY_HORIZON} day")
        axes[0].legend(fontsize=6)

        axes[1].hist(ic_vals, bins=50, color=COLORS["blue"])
        axes[1].axvline(0, color=COLORS["neutral"], linewidth=0.5)
        axes[1].axvline(ic_mean, color=COLORS["amber"], linestyle="--", label="Mean")
        axes[1].set_xlabel("Information coefficient")
        axes[1].set_ylabel("Sessions")
        # 显示文字：同一组每日观测值的分布
        axes[1].set_title("Distribution of the same daily values")
        axes[1].legend(fontsize=6)

        # 显示文字：两幅子图。左图在每个交易日绘制一个信息系数。观测形成一条密集带，大致在正负四分之三之间摆动，既没有趋势，也没有明显较为平静或剧烈波动的时段。在这一刻度下，表示均值的虚线与零线重合。右图是同一组数值的直方图。分布呈宽阔的单峰，几乎覆盖负一到正一的整个区间，中心接近零，均值虚线与零线难以区分。
        show_with_alt(
            fig,
            "Two panels. The left plots one information coefficient per session across the "
            "sample, a dense band swinging between roughly plus and minus three quarters with "
            "no trend and no quiet or turbulent stretches, around a dashed mean line that sits "
            "on top of the zero line at this scale. The right is a histogram of the same "
            "values: a single broad hump spanning nearly the full range from minus one to "
            "plus one, centered close to zero, with its dashed mean line indistinguishable "
            "from the zero line.",
        )

# %% tags=[]
# 核心信号的五分组收益
if KEY_SIGNAL in AVAILABLE_SIGNALS:
    # 计算五分组收益
    d = text_features.select(
        ["timestamp", "symbol", KEY_SIGNAL, RET_COL_BY_HORIZON[KEY_HORIZON]]
    ).drop_nulls()

    # 排名后分成五组
    d = d.with_columns(
        (
            (pl.col(KEY_SIGNAL).rank(method="average").over("timestamp") - 1)
            / (pl.len().over("timestamp") - 1).clip(lower_bound=1)
        ).alias("rank_pct")
    ).with_columns(
        pl.when(pl.col("rank_pct") < 0.2)
        .then(pl.lit("Q1"))
        .when(pl.col("rank_pct") < 0.4)
        .then(pl.lit("Q2"))
        .when(pl.col("rank_pct") < 0.6)
        .then(pl.lit("Q3"))
        .when(pl.col("rank_pct") < 0.8)
        .then(pl.lit("Q4"))
        .otherwise(pl.lit("Q5"))
        .alias("quintile")
    )

    # 各五分组的平均收益
    quintile_returns = (
        d.group_by("quintile")
        .agg(
            [
                pl.col(RET_COL_BY_HORIZON[KEY_HORIZON]).mean().alias("mean_ret"),
                pl.len().alias("n_obs"),
            ]
        )
        .sort("quintile")
    )

    # 显示文字：按 `{KEY_SIGNAL}` 分组的远期收益，期限为 `{KEY_HORIZON}` 天：
    print(f"Forward return by {KEY_SIGNAL} bucket, {KEY_HORIZON}-day horizon:")
    print(quintile_returns)

# %% [markdown] tags=[]
# <a id="why-the-buckets-are-not-the-same-size"></a>
#
# ### 为什么各组大小不同
#
# 按固定排名百分位切成五组，各组的观测数理应大致相同，但此处并非如此。造成这一现象的两种原因，应分别解读：
#
# - **并列值。** `rank(method="average")` 对相同取值赋予相同排名。一整批并列观测会落在同一百分位，全部进入同一组。`weighted_surprise` 是意外度与情绪*符号*的乘积；情绪恰为零时，该信号一定恰等于零。此外，离散的意外度指标本身也会重复取值。
# - **每日横截面太小。** 如果某天只有寥寥几只股票得到报道，就根本无法将其均分为五组。在每个这类日期上，取整误差的方向都相同。
#
# 下面逐日检查这两个原因，因为排名本来就是逐日进行。把所有日期合起来计数，回答的是另一个问题。无论哪种影响较大，对图形解读的后果都一样：第一组和最后一组并非恰好是信号最低和最高的五分之一；对两者的比较，实际是在比较大小和构成都不相同的组。

# %% [markdown] tags=[]
# 结果表明两种原因都存在，横截面太小的问题更严重。典型日期中只有个位数的股票，无法均分成五组，而多数日期也至少有一对并列值。这两种现象均非代码缺陷，而是用新闻覆盖构造信号时样本本来的样子：任何一天，股票池中只有少数标的得到报道。因此分位分组在此处并不合适，更应该看每日信息系数；它需要在每日横截面内排名，却并不要求各组大小相同。

# %% tags=[]
if KEY_SIGNAL in AVAILABLE_SIGNALS:
    per_date = (
        d.group_by("timestamp")
        .agg(
            [
                pl.len().alias("n"),
                pl.col(KEY_SIGNAL).n_unique().alias("distinct"),
            ]
        )
        .with_columns((1 - pl.col("distinct") / pl.col("n")).alias("tied_share"))
    )

    # 显示文字：评估日期数：`{len(per_date):,}`
    print(f"Dates evaluated: {len(per_date):,}")
    # 显示文字：每日横截面标的数：最少 `{per_date['n'].min()}`，中位数 `{per_date['n'].median():.0f}`，最多 `{per_date['n'].max()}`
    print(
        "Cross-section size per date: "
        f"min {per_date['n'].min()}, median {per_date['n'].median():.0f}, "
        f"max {per_date['n'].max()}"
    )
    # 显示文字：当日观测中与其他观测同值的占比：中位数 `{per_date['tied_share'].median():.1%}`，最大值 `{per_date['tied_share'].max():.1%}`
    print(
        "Share of a date's observations that share a value with another: "
        f"median {per_date['tied_share'].median():.1%}, max {per_date['tied_share'].max():.1%}"
    )
    # 显示文字：至少有一对并列值的日期：`{(per_date['tied_share'] > 0).mean():.1%}`
    print(f"Dates with at least one tie: {(per_date['tied_share'] > 0).mean():.1%}")
    # 显示文字：各组观测数：
    print(
        "Bucket sizes: "
        + str(
            dict(
                zip(
                    quintile_returns["quintile"].to_list(),
                    quintile_returns["n_obs"].to_list(),
                    strict=True,
                )
            )
        )
    )

# %% tags=[]
# 绘制五分组收益
if KEY_SIGNAL in AVAILABLE_SIGNALS:
    fig, ax = plt.subplots(figsize=FIGSIZE["single"])

    quintiles = quintile_returns["quintile"].to_list()
    returns_bps = [r * 10000 for r in quintile_returns["mean_ret"].to_list()]
    counts = quintile_returns["n_obs"].to_list()

    # 以渐变色表示各组的顺序，最深色代表最高信号值，读者不必查阅坐标轴便能了解排序方向。
    quintile_colors = [
        COLORS["silver_muted"],
        COLORS["recede"],
        COLORS["slate"],
        COLORS["blue_light"],
        COLORS["blue"],
    ]
    bars = ax.bar(quintiles, returns_bps, color=quintile_colors)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.5)
    # 显示文字：按 `{KEY_SIGNAL}` 分组，最左侧信号最低
    ax.set_xlabel(f"{KEY_SIGNAL} bucket, lowest signal at the left")
    # 显示文字：平均 `{KEY_HORIZON}` 天远期收益（基点）
    ax.set_ylabel(f"Mean {KEY_HORIZON}-day forward return, basis points")
    # 显示文字：各 `{KEY_SIGNAL}` 分组的远期收益
    ax.set_title(f"Forward return by {KEY_SIGNAL} bucket")

    for bar, val, count in zip(bars, returns_bps, counts, strict=True):
        ax.annotate(
            f"{val:.1f}\nn={count:,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3 if val >= 0 else -14),
            textcoords="offset points",
            ha="center",
            fontsize=6,
        )

    # 显示文字：五根柱各代表一个信号分组，从左到右按信号值由低到高排列。每根柱都标出了以基点计的平均远期收益和对应的观测数。柱高没有随分组顺序逐组上升或下降。最左边的柱最高，最右边的柱最低，中间三根的高度介于两者之间，没有单调次序。观测数最多的一组超过最少一组的两倍。
    show_with_alt(
        fig,
        "Five bars, one per signal bucket, ordered from the lowest signal values on the left "
        "to the highest on the right, each labeled with its mean forward return in basis "
        "points and the number of observations behind it. The heights do not rise or fall "
        "across the buckets: the tallest bar is the leftmost and the shortest is the "
        "rightmost, with the middle three between them in no order. The observation counts "
        "differ from one another by more than a factor of two.",
    )

# %% [markdown] tags=[]
# <a id="5-save-results"></a>
#
# ## 5. 保存结果

# %% tags=[]
# 创建输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 保存汇总表
summary_path = OUTPUT_DIR / "text_signal_summary.parquet"
summary_df.write_parquet(summary_path)
# 显示文字：汇总表已保存到：`{summary_path}`
print(f"Saved summary to: {summary_path}")

# 保存每日 IC 序列
if daily_ic_rows:
    daily_ic_df = pl.concat(daily_ic_rows, how="vertical_relaxed")
    daily_ic_path = OUTPUT_DIR / "daily_ic.parquet"
    daily_ic_df.write_parquet(daily_ic_path)
    # 显示文字：每日 IC 已保存到：`{daily_ic_path}`
    print(f"Saved daily IC to: {daily_ic_path}")

# 保存每日多空收益序列
if daily_ls_rows:
    daily_ls_df = pl.concat(daily_ls_rows, how="vertical_relaxed")
    daily_ls_path = OUTPUT_DIR / "daily_long_short.parquet"
    daily_ls_df.write_parquet(daily_ls_path)
    # 显示文字：每日多空收益已保存到：`{daily_ls_path}`
    print(f"Saved daily long-short to: {daily_ls_path}")

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **在本样本中，四种信号都无法与零区分。** 在所有受检期限上，信息比率都接近零，t 统计量也远未达到足以给这些信号排序的门槛。本笔记本展示了信号的构造和评估方法，但没有得到有预测力的信号。给四个这么小的数值排出高低，报告的只会是噪声。
# 2. **五分组排序没有证实这些信号在构造时要表达的方向。** 按构造方法判为看涨的一组，收益并未高于判为看跌的一组。各组收益既不单调递增，也不单调递减。
# 3. **解读分位组排序之前，先检查各组的观测数。** 当信号值重复，或某天的股票太少、无法均分为五组时，按等距百分位切分得不到大小相同的组。这两种情形在根据新闻报道构造的信号中都很常见。一旦组的大小不等，最低组和最高组就不能分别代表两端的五分之一。此时比较的是大小和构成均不同的两组。
# 4. **每个日期计算一个系数，再对这些系数取平均。** 这样，观测单位就成了日期，持续存在的横截面倾向也就无法像跨日期合并观测时那样，被误认成预测能力。不过，逐日计算并未解决标准误的问题。这里的 t 统计量用每日系数的均值除以未经校正的标准误 `std / sqrt(n)`。在 5 天和 20 天的期限上，相邻日期采用的远期收益区间相互重叠，因此这些系数存在序列相关，得到的置信区间偏窄。由于没有任何信号接近门槛，本笔记本的结论不受影响。如果某个信号接近门槛，则须先采用 Newey–West 校正或分块自助法，才能报告其 t 统计量。
# 5. **阴性结果也是结果，检出这样的结果正是评估的目的。** 生成这些特征的流程可以正常运行，但生成的特征在这里没有可测得的预测优势。应当先构造，再评估，最后作决定。构造出信号本身不足以作为决定的依据。
#
# <a id="how-this-evaluation-is-set-up"></a>
#
# ### 评估设置
#
# 特征原样取自 `07_news_return_signals`，本笔记本没有重新计算标签。载入的远期收益已经应用了滞后设置，并与可交易日期对齐，因此本笔记本不会引入上游特征笔记本中原本不存在的前视偏差。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数字的适用范围
#
# 本次评估仅涵盖一个样本期内的一部分股票，新闻覆盖在股票之间和时间上都不均匀。`07_news_return_signals` 在本笔记本读取数据前就剔除了新闻覆盖不足的股票，因此股票能否纳入这里的股票池取决于其新闻覆盖情况，这本身就是一种筛选。本次评估没有检验文本信号在更长期限、更大股票池中或与价格特征结合时是否有效。与价格特征相结合是第 12 章的主题。

# %% tags=[]
# 保存运行元数据，便于复现
run_metadata = {
    "horizons": list(CONFIG.horizons),
    "min_assets_per_day": CONFIG.min_assets_per_day,
    "quantiles": CONFIG.quantiles,
    "signals_evaluated": AVAILABLE_SIGNALS,
    "n_observations": len(text_features),
    "n_assets": text_features["symbol"].n_unique(),
    "date_range": {
        "min": str(text_features["timestamp"].min()),
        "max": str(text_features["timestamp"].max()),
    },
    "input_file": str(text_features_path),
}

metadata_path = OUTPUT_DIR / "run_metadata.json"
with open(metadata_path, "w") as f:
    json.dump(run_metadata, f, indent=2)
# 显示文字：运行元数据已保存到：`{metadata_path}`
print(f"Run metadata saved to: {metadata_path}")

# 显示文字：文本特征评估完成
print("\nText feature evaluation complete")
