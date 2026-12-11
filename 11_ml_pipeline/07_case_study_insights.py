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
# <a id="case-study-insights-linear-models"></a>
#
# # 案例研究的启示：线性模型
#
# **Docker 镜像**：`ml4t`
#
# **目的**：汇总并比较各案例的线性模型
# （OLS、岭回归、Lasso 和弹性网络）。`case_studies/{cs}/13_model_analysis.py` 提供单个案例的深入分析，本篇从九个案例的整体视角比较结果。
#
# **学习目标**
#
# - 对每个案例，找出主标签上 IC 最高且结果完整的线性配置，阅读其逐日横截面 Spearman IC 的均值及 HAC 区间
# - 在各案例的主标签上比较 OLS、岭回归、Lasso 和弹性网络
# - 根据各折的 IC 分布和 ICIR 诊断评估稳定性
# - 将比较扩展到不同标签（预测期限），并从分类与回归互换评估指标的两个方向观察结果
# - 检查各案例的系数符号一致性、Lasso 稀疏度以及入选特征的重合程度
#
# **书中对应内容**：第 11.6 节“案例研究的启示”。
#
# **预备条件**：各案例的 `06_linear.py` 流水线须已将线性模型结果写入
# `run_log/registry.db`。第 01 至 06 本教学笔记本介绍本篇涉及的基础方法。

# %% tags=[]
# 中文说明
# 案例研究的启示：从结果登记库汇总各案例的线性模型。
"""Case Study Insights: Linear - cross-case-study aggregation from the registry."""

import sqlite3
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ml4t.diagnostic 使用 dlopen 加载 cudart；先加载 torch，以便其附带的 CUDA 运行时优先。这与 case_studies/utils/model_analysis.py 使用的优先级规则一致。
import torch  # noqa: F401
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import roc_auc_score

from case_studies.research.population import retired_prediction_hashes
from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    PRIMARY_LABELS,
    SHORT_NAMES,
)
from case_studies.utils.insight_chapter import (
    SYMMETRY_TABLE_SCHEMA,
    discover_symmetry_pairs,
    plot_cross_cs_forest,
    plot_rolling_daily_ic,
)
from case_studies.utils.model_analysis import (
    load_predictions,
)
from utils.paths import get_case_study_dir, registry_readonly_uri
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
FAMILY = "linear"

# %% [markdown] tags=[]
# <a id="complete-result-guard"></a>
#
# ## 确保结果完整
#
# 模型结果必须满足两项条件才可比较：每一折的 IC 均有定义，而且验证日的覆盖数达到该标签下的最大值。本地加载器会排除任何一折 IC 为空的预测结果，并在排名之前剔除覆盖较短、仅填入部分结果的配置。


# %% tags=[]
METRICS_QUERY = """
    SELECT t.training_hash, t.family, t.config_name, t.label,
           p.prediction_hash, p.checkpoint_value, p.checkpoint_kind,
           pm.ic_mean, pm.ic_std, pm.ic_mean_daily, pm.ic_se_hac,
           pm.ic_ci_lo, pm.ic_ci_hi, pm.ic_t_hac, pm.ic_p_hac,
           pm.ic_n_days, pm.ic_hac_lag,
           pm.auc_mean_daily, pm.auc_se_hac, pm.auc_ci_lo, pm.auc_ci_hi,
           pm.auc_n_days,
           (SELECT COUNT(*) FROM fold_metrics fm
            WHERE fm.prediction_hash = p.prediction_hash AND fm.ic IS NULL) AS n_null_folds
    FROM training_runs t
    JOIN prediction_sets p ON p.training_hash = t.training_hash
    JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
    WHERE t.family = ? AND p.split = 'validation'
"""
FINITE_METRIC_FIELDS = [
    "ic_mean_daily",
    "ic_se_hac",
    "ic_ci_lo",
    "ic_ci_hi",
    "ic_t_hac",
    "ic_p_hac",
    "ic_n_days",
    "ic_hac_lag",
]


# %% [markdown] tags=[]
# 加载器保留确切的训练标识和预测标识，使后续每项统计与系数分析都能追溯到登记库选中的唯一产物。
#
# 它还会排除重新拟合后已经退役的旧版本。案例若对修正过的输入产物重新拟合，会发布新的预测标识及取代旧版的快照。已退役行仍留在登记库，因为替换历史本身就是证据。这份记录位于 `official_populations`，比下文连接的表高一层。因此仅查询到 `prediction_metrics`，在实际只有一项结果时也会看到两行。仅凭数字无法区分：如果只是重新声明输入，计算及所有指标会逐位相同。直接用 `max` 或 `ORDER BY created_at` 会随意选出其中一行，表面上却像正确完成了选择。


# %% tags=[]
def load_complete_metrics(
    case_study: str,
    *,
    label: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 载入不退化且在各标签内覆盖度最高的线性模型指标。
    """Load nondegenerate linear metrics with maximum coverage per label."""
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    query = METRICS_QUERY
    params: list[str] = [FAMILY]
    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    with sqlite3.connect(registry_readonly_uri(db_path), uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(query, params).fetchall()]
        retired = retired_prediction_hashes(connection)
    if not rows:
        return pl.DataFrame()
    df = pl.DataFrame(rows, infer_schema_length=None)
    return (
        df.filter(
            ~pl.col("prediction_hash").is_in(list(retired))
            & (pl.col("n_null_folds") == 0)
            & pl.all_horizontal(
                pl.col(column).is_not_null() & pl.col(column).is_finite()
                for column in FINITE_METRIC_FIELDS
            )
        )
        .with_columns(_max_n_days=pl.col("ic_n_days").max().over("label"))
        .filter(pl.col("ic_n_days") == pl.col("_max_n_days"))
        .drop("_max_n_days", "n_null_folds")
    )


# %% [markdown] tags=[]
# <a id="resolving-a-tie-for-rank-one"></a>
#
# ### 处理第一名并列
#
# 两行的日均 IC 相同可能有两种原因，其中只有一种真正有歧义。仅凭 `config_name` 无法唯一识别配置，因为不同代际可复用名称，而背后的参数却发生变化。直接合并会变成按哈希顺序随意选择。另一种情况是重新拟合仅重新声明了输入，除两个哈希外整行逐位相同。要求这两个哈希以外的所有列都一致，就能在此处不读取训练规范的情况下，区分真正歧义与重复记录。
#
# 第三种情形也正是本章关注的：若岭回归的收缩小到在数值上不起作用，它会复现 OLS。登记库随后会出现两到三行，所有统计精确到末位均相同，只有配置名不同。在 `fwd_ret_24h` 上，`crypto_perps_funding` 正有这种情况：`ols`、`ridge_a0.001` 和 `ridge_a0.01` 的 IC、标准误与日期数全部一致。测量结果本身无歧义，因此按字母顺序取第一个名称，将其余名称记到 `tied_configs` 并打印，无需因此放弃本节绘图。若任何实测列有差异，则仍属真正的歧义，程序会抛出异常。
#
# 实现时使用“除重新拟合会改变的两个标识以外的所有列”，而非另列待比较的字段清单。后者等于复制一份 `METRICS_QUERY` 并要求同步维护：最初一稿虽声称覆盖所有统计量，却遗漏了 `ic_mean` 和 `ic_std`。

# %% tags=[]
TIE_IDENTITY_EXCLUDED = frozenset({"training_hash", "prediction_hash"})
TIE_NAME_ONLY = frozenset({"config_name"})


def resolve_generation_tie(tied: pl.DataFrame, what: str) -> pl.DataFrame:
    # 中文说明
    # 将确实代表同一项测量的行合并；若并列存在实质歧义则抛出异常。
    #
    # 添加 `tied_configs` 列：若合并了多个并列配置，则记录其名称，否则为空。
    """Collapse rows recording one measurement; raise when the tie is a real ambiguity.

    Adds `tied_configs`, which names the tied configurations when several of them were
    collapsed and is null otherwise.
    """
    no_tie = pl.lit(None, dtype=pl.Utf8).alias("tied_configs")
    if tied.height == 1:
        return tied.with_columns(no_tie)
    fields = [column for column in tied.columns if column not in TIE_IDENTITY_EXCLUDED]
    differing = [column for column in fields if tied[column].n_unique() > 1]
    names = sorted(tied["config_name"].unique().to_list()) if "config_name" in tied.columns else []
    if not differing:
        return tied.sort("prediction_hash").head(1).with_columns(no_tie)
    if set(differing) <= TIE_NAME_ONLY:
        return (
            tied.sort("config_name")
            .head(1)
            .with_columns(pl.lit(", ".join(names)).alias("tied_configs"))
        )
    raise RuntimeError(
        f"{what}: daily-IC rank one is ambiguous"
        + (f" between {', '.join(names)}" if names else "")
        + f"; the tied rows differ on {', '.join(differing)}"
    )


def report_name_only_ties(frame: pl.DataFrame, what: str) -> None:
    # 中文说明
    # 打印仅因其他字段均相同而按名称顺序确定的选择。
    """Print the selections that were decided by name order because nothing else differed."""
    if "tied_configs" not in frame.columns:
        return
    ties = frame.filter(pl.col("tied_configs").is_not_null())
    if ties.is_empty():
        return
    # 显示文字：`{what}`：全部记录指标均并列，归到第一个名称下：
    print(f"{what}: tied on every recorded statistic, carried under the first name:")
    for row in ties.iter_rows(named=True):
        who = row.get("short_name") or row.get("case_study") or ""
        print(f"  {who} {row.get('label', '')}: {row['tied_configs']}")


# %% [markdown] tags=[]
# 在选择日均 IC 最高者前，主标签收集程序会对每个案例独立执行相同的完整性规则。


# %% tags=[]
def collect_complete_rank1(case_studies: list[str]) -> pl.DataFrame:
    # 中文说明
    # 对每个主标签返回 IC 最高的完整线性结果。
    """Return the highest-IC complete linear result per primary label."""
    frames = []
    for cs in case_studies:
        label = PRIMARY_LABELS[cs]
        df = load_complete_metrics(cs, label=label)
        if df.is_empty():
            raise RuntimeError(f"{cs}: no complete linear result for {label}")
        best_ic = df["ic_mean_daily"].max()
        winner = df.filter(pl.col("ic_mean_daily") == best_ic)
        # 同一配置的两个代际并列是重复记录，并无歧义：重新拟合以新的训练哈希写出第二组预测，分数逐位一致。fx_pairs 的每个线性配置都有这样两个代际。
        winner = resolve_generation_tie(winner, f"{cs}: primary linear")
        frames.append(
            winner.with_columns(
                case_study=pl.lit(cs),
                short_name=pl.lit(SHORT_NAMES[cs]),
            )
        )
    if len(frames) != len(case_studies):
        raise RuntimeError("primary linear coverage is incomplete")
    return pl.concat(frames, how="diagonal_relaxed")


# %% [markdown] tags=[]
# HAC 推断根据确切选中的预测产物重新计算。先按时间排列逐日相关系数，再用 Bartlett 权重的 Newey–West 方法，避免登记库中某些既有区间受折顺序影响的问题。


# %% tags=[]
def _daily_ic_values(row: dict, target_column: str | None = None) -> np.ndarray:
    # 中文说明
    # 针对明确指定的产物目标，按时间顺序载入逐日 IC 值。
    """Load chronological daily IC values against an explicit artifact target."""
    parquet = (
        get_case_study_dir(row["case_study"])
        / "run_log"
        / "predictions"
        / row["prediction_hash"]
        / "predictions.parquet"
    )
    schema = pl.scan_parquet(parquet).collect_schema()
    score = "y_score" if "y_score" in schema else "prediction"
    actual = target_column or ("y_true" if "y_true" in schema else "actual")
    if actual not in schema:
        raise RuntimeError(
            f"{row['case_study']}: prediction artifact lacks target column {actual!r}"
        )
    daily = (
        pl.scan_parquet(parquet)
        .select("timestamp", score, actual)
        .group_by("timestamp")
        .agg(
            pl.corr(score, actual, method="spearman").alias("ic"),
            (pl.col(score).is_finite() & pl.col(actual).is_finite()).sum().alias("n_obs"),
        )
        .filter((pl.col("n_obs") >= 5) & pl.col("ic").is_finite())
        .sort("timestamp")
        .collect()
    )
    return daily["ic"].to_numpy()


# %% tags=[]
def _bartlett_hac(values: np.ndarray, lag: int, case_study: str) -> dict[str, float]:
    # 中文说明
    # 对已排序观测返回均值及采用 Bartlett 权重的 Newey–West 推断结果。
    """Return mean and Bartlett Newey-West inference for ordered observations."""
    n_days = len(values)
    if n_days < 3:
        raise RuntimeError(f"{case_study}: fewer than three daily IC observations")
    mean_ic = float(values.mean())
    residuals = values - mean_ic
    lag = min(lag, n_days - 1)
    long_run_sum = float(residuals @ residuals)
    for offset in range(1, lag + 1):
        weight = 1.0 - offset / (lag + 1.0)
        long_run_sum += 2.0 * weight * float(residuals[offset:] @ residuals[:-offset])
    variance = long_run_sum / n_days**2 * n_days / (n_days - 1)
    if variance < -1e-15:
        raise RuntimeError(f"{case_study}: negative HAC variance {variance}")
    variance = max(variance, 0.0)
    standard_error = float(np.sqrt(variance))
    if not np.isfinite(standard_error) or standard_error == 0.0:
        raise RuntimeError(f"{case_study}: degenerate HAC standard error")
    t_hac = mean_ic / standard_error
    critical = float(stats.t.ppf(0.975, n_days - 1))
    return {
        "ic_mean_daily": mean_ic,
        "ic_n_days": float(n_days),
        "ic_se_hac": standard_error,
        "ic_ci_lo": mean_ic - critical * standard_error,
        "ic_ci_hi": mean_ic + critical * standard_error,
        "ic_t_hac": t_hac,
        "ic_p_hac": float(2.0 * stats.t.sf(abs(t_hac), n_days - 1)),
        "ic_hac_lag": float(lag),
    }


# %% tags=[]
def chronological_hac(row: dict, target_column: str | None = None) -> dict[str, float]:
    # 中文说明
    # 按时间顺序重算逐日 IC，并进行 Bartlett–Newey–West 推断。
    """Recompute daily IC and Bartlett Newey-West inference in time order."""
    values = _daily_ic_values(row, target_column=target_column)
    return _bartlett_hac(values, int(row["ic_hac_lag"]), row["case_study"])


# %% [markdown] tags=[]
# 只替换选中行的推断结果，保留确切的训练和预测标识，供后续系数与分折诊断使用。


# %% tags=[]
def replace_with_chronological_hac(
    selected: pl.DataFrame, target_column: str | None = None
) -> pl.DataFrame:
    # 中文说明
    # 将选中行与针对指定目标重算的推断结果绑定。
    """Bind selected rows to inference recomputed against an explicit target."""
    rows = []
    for row in selected.iter_rows(named=True):
        row.update(chronological_hac(row, target_column=target_column))
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


# %% [markdown] tags=[]
# 如果组内两个产物的最高日均 IC 并列且存在实质歧义，每项分组比较都会停止，避免用行顺序决定本节最终报告哪个配置。


# %% tags=[]
def select_unique_best(frame: pl.DataFrame, groups: list[str]) -> pl.DataFrame:
    # 中文说明
    # 在每个指定组中选出日均 IC 最高的一行。
    #
    # 若并列行的任何实测指标不同，就抛出异常，因为行顺序不应决定所报告的配置。有两类并列可以确定地处理：一是同一配置的两代结果，在新训练哈希下写出的预测，其分数逐位相同；二是两三个配置所有记录指标一致，只有名称不同。`tied_configs` 中通过 `resolve_generation_tie` 标明第二种情况。
    """Select one highest daily-IC row in every requested group.

    Raises on a tie whose rows differ on anything measured, because row order must never
    decide which configuration a section reports. Two ties resolve instead, and neither is
    a judgement call: two generations of one configuration, where a refit wrote a second
    prediction set under a new training hash with bit-identical scores, and two or three
    configurations whose every recorded statistic agrees and which differ only in name.
    `resolve_generation_tie` names the second kind in `tied_configs`.
    """
    winners = []
    for group in frame.partition_by(groups, maintain_order=True):
        best_ic = group["ic_mean_daily"].max()
        best = group.filter(pl.col("ic_mean_daily") == best_ic)
        identity = {column: group[0, column] for column in groups}
        best = resolve_generation_tie(best, str(identity))
        winners.append(best)
    return pl.concat(winners, how="diagonal_relaxed") if winners else pl.DataFrame()


# %% [markdown] tags=[]
# 分折诊断使用上面已经选定的确切完整配置，不再独立进行第二次排名。


# %% tags=[]
def collect_selected_fold_ic(selected: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 对主标签的确切入选配置载入各折指标。
    """Load fold metrics for the exact primary-label selections."""
    frames = []
    for row in selected.iter_rows(named=True):
        db_path = get_case_study_dir(row["case_study"]) / "run_log" / "registry.db"
        with sqlite3.connect(registry_readonly_uri(db_path), uri=True) as connection:
            records = connection.execute(
                """
                SELECT fold_id, ic, ic_std, n_entities, rmse, mae
                FROM fold_metrics WHERE prediction_hash = ? ORDER BY fold_id
                """,
                (row["prediction_hash"],),
            ).fetchall()
        folds = pl.DataFrame(
            records,
            schema=["fold_id", "ic", "ic_std", "n_entities", "rmse", "mae"],
            orient="row",
        )
        if folds.is_empty() or folds["ic"].null_count() > 0:
            raise RuntimeError(f"{row['case_study']}: selected result has missing fold IC")
        frames.append(
            folds.with_columns(
                case_study=pl.lit(row["case_study"]),
                short_name=pl.lit(row["short_name"]),
            )
        )
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


# %% [markdown] tags=[]
# 多标签比较在每个“案例 × 标签”组合内分别执行完整覆盖筛选。


# %% tags=[]
def collect_complete_multi_label(
    case_studies: list[str],
    label_resolver,
) -> pl.DataFrame:
    # 中文说明
    # 对每个指定标签返回 IC 最高且完整的结果。
    """Return the highest-IC complete result for each requested label."""
    frames = []
    for cs in case_studies:
        for label in label_resolver(cs):
            df = load_complete_metrics(cs, label=label)
            if df.is_empty():
                continue
            winner = select_unique_best(df, ["label"])
            frames.append(
                winner.with_columns(
                    case_study=pl.lit(cs),
                    short_name=pl.lit(SHORT_NAMES[cs]),
                )
            )
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


# %% [markdown] tags=[]
# <a id="1-scope-and-coverage"></a>
#
# ## 1. 范围与覆盖情况
#
# 线性模型是第 12 章梯度提升、第 13 章时间序列深度学习、第 14 章潜在因子模型的比较基准。各案例的主标签在 `PRIMARY_LABELS` 中预先固定，主指标为逐日横截面 Spearman IC 的均值。按登记库中的覆盖与 IC 字段选择配置，再对选定预测产物的逐日 IC 先按时间排序后重算 HAC 推断。

# %% tags=[]
coverage_rows = []
for cs in CASE_STUDY_IDS:
    primary = PRIMARY_LABELS[cs]
    df = load_complete_metrics(cs)
    if df.is_empty():
        coverage_rows.append(
            {
                "case_study": SHORT_NAMES[cs],
                "primary_label": primary,
                "n_labels": 0,
                "n_complete_configs_primary": 0,
            }
        )
        continue
    n_labels = df["label"].n_unique()
    n_configs_primary = df.filter(pl.col("label") == primary)["config_name"].n_unique()
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[cs],
            "primary_label": primary,
            "n_labels": n_labels,
            "n_complete_configs_primary": n_configs_primary,
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
# 显示文字：各案例完整的线性模型覆盖情况（主标签及已训练的标签）：
print("Complete linear coverage per case study (primary label and labels trained):")
coverage_df

# %% [markdown] tags=[]
# <a id="2-cross-cs-forest-of-highest-ic-linear-configurations"></a>
#
# ## 2. 各案例最高 IC 线性配置的森林图
#
# 对每个案例，选出主标签日均 IC 最高的线性配置，并绘出 HAC 区间。实心标记表示 $|t_{HAC}| > 2$（置信区间不包含零），空心表示置信区间覆盖零。

# %% tags=[]
rank1 = replace_with_chronological_hac(collect_complete_rank1(CASE_STUDY_IDS))
report_name_only_ties(rank1, "Primary label")
# 显示文字：各案例 IC 最高且结果完整的线性配置（主标签，日均 IC ± HAC 95% 置信区间）：
print(
    "Highest-IC complete linear configuration per case study "
    "(primary label, mean daily IC ± HAC 95 % CI):"
)
rank1.select(
    "short_name",
    "label",
    "config_name",
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_ci_lo").round(4).alias("ci_lo"),
    pl.col("ic_ci_hi").round(4).alias("ci_hi"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
    pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
)

# %% tags=[]
fig, ax = plot_cross_cs_forest(
    rank1,
    family=FAMILY,
    title="Mean daily IC by case study, with HAC intervals",
)
# 显示文字：日均 IC（HAC 95% 置信区间）
ax.set_xlabel("Mean daily IC (HAC 95 % CI)")
# 显示文字：日均信息系数及 HAC 区间的森林图，每行对应一个案例的主标签，零处画竖线。
show_with_alt(
    fig,
    "Forest plot of mean daily information coefficient with HAC intervals, one row "
    "per case study on its primary label, against a vertical line at zero.",
)

# %% tags=[]
significant = rank1.filter((pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))
overlapping = rank1.filter(~((pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0)))
sig_names = ", ".join(significant.sort("short_name")["short_name"].to_list())
overlap_names = ", ".join(overlapping.sort("short_name")["short_name"].to_list())
# 显示文字：在 **`{rank1.height}` 个主标签中有 `{significant.height}` 个**的 HAC 区间不含零（`{sig_names}`）；其余 `{overlap_names}` 的区间包含零。ETF 结果现选用覆盖完整的岭回归拟合，覆盖较短或退化的 L1 拟合无资格参与比较。这些都是从整理过的登记库读取的验证估计，并未重新跨案例选择模型。
display(
    Markdown(
        f"The HAC interval excludes zero for **{significant.height} of {rank1.height}** primary "
        f"labels ({sig_names}). It overlaps zero for {overlap_names}. The ETF result now selects "
        "the full-coverage Ridge fit; shorter or degenerate L1 fits are not eligible for this "
        "comparison. These are validation estimates read from the curated registries, not a new "
        "cross-case-study model selection exercise."
    )
)

# %% [markdown] tags=[]
# <a id="3-regularization-comparison"></a>
#
# ## 3. 正则化方法比较
#
# 选择哪类正则化，对主标签的 IC 影响有多大？在每个案例中分别选出 OLS、岭回归、Lasso 和弹性网络中 IC 最高的配置，比较日均 IC 及 HAC 区间；再绘制岭回归的正则化路径及 HAC 区间带。置信水平标在坐标轴上。


# %% tags=[]
def family_from_config(s: pl.Expr) -> pl.Expr:
    return (
        pl.when(s.str.starts_with("ols"))
        .then(pl.lit("ols"))
        .when(s.str.starts_with("ridge"))
        .then(pl.lit("ridge"))
        .when(s.str.starts_with("lasso"))
        .then(pl.lit("lasso"))
        .when(s.str.starts_with("enet"))
        .then(pl.lit("elastic_net"))
        .otherwise(pl.lit("other"))
    )


# %% tags=[]
reg_rows = []
for cs in CASE_STUDY_IDS:
    primary = PRIMARY_LABELS[cs]
    df = load_complete_metrics(cs, label=primary)
    if df.is_empty():
        continue
    df = df.filter(pl.col("ic_mean_daily").is_not_null())
    df = df.with_columns(
        reg_family=family_from_config(pl.col("config_name")),
        short_name=pl.lit(SHORT_NAMES[cs]),
        case_study=pl.lit(cs),
    )
    reg_rows.append(df)

reg_df = pl.concat(reg_rows, how="diagonal_relaxed") if reg_rows else pl.DataFrame()

# 对每个“案例 × 正则化方法”组合选取排名第一的配置
reg_best = replace_with_chronological_hac(
    select_unique_best(reg_df, ["case_study", "reg_family"])
).select(
    "case_study",
    "short_name",
    "reg_family",
    "config_name",
    "prediction_hash",
    "ic_mean_daily",
    "ic_ci_lo",
    "ic_ci_hi",
    "ic_t_hac",
)

# 转为宽表以便展示
ic_pivot = reg_best.pivot(on="reg_family", index="short_name", values="ic_mean_daily").sort(
    "short_name"
)
# 显示文字：各正则化方法的日均 IC（主标签上的完整结果）：
print("Mean daily IC by regularization family (complete primary-label results):")
ic_pivot

# %% [markdown] tags=[]
# <a id="figure-regularization-family-comparison"></a>
#
# ### 图解各正则化方法的对比
#
# 在分组图中，缺少某一方法的结果时保留空缺，不能填零。


# %% tags=[]
def regularization_metric(
    frame: pl.DataFrame,
    case_studies: list[str],
    column: str,
) -> np.ndarray:
    # 中文说明
    # 按图中案例顺序对齐某种正则化方法的一项指标。
    """Align one regularization metric to the chart's case-study order."""
    lookup = dict(zip(frame["short_name"].to_list(), frame[column].to_list(), strict=True))
    return np.array([lookup.get(case_study, np.nan) for case_study in case_studies], dtype=float)


# %% tags=[]
families_present = ["ols", "ridge", "lasso", "elastic_net"]
plot_data = reg_best.filter(pl.col("reg_family").is_in(families_present)).sort(
    ["short_name", "reg_family"]
)

fig, ax = plt.subplots(figsize=(11, 5))
cs_order = sorted(plot_data["short_name"].unique().to_list())
x = np.arange(len(cs_order))
width = 0.2
fam_colors = {
    "ols": COLORS["neutral"],
    "ridge": COLORS["blue"],
    "lasso": COLORS["amber"],
    "elastic_net": COLORS["copper"],
}

for i, fam in enumerate(families_present):
    sub = plot_data.filter(pl.col("reg_family") == fam)
    ic = regularization_metric(sub, cs_order, "ic_mean_daily")
    lo = regularization_metric(sub, cs_order, "ic_ci_lo")
    hi = regularization_metric(sub, cs_order, "ic_ci_hi")
    err = np.vstack([ic - lo, hi - ic])
    ax.bar(
        x + (i - 1.5) * width,
        ic,
        width=width,
        yerr=err,
        capsize=2,
        color=fam_colors[fam],
        alpha=0.9,
        label=fam.replace("_", " ").title(),
    )

ax.set_xticks(x)
ax.set_xticklabels(cs_order, rotation=35, ha="right")
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
# 显示文字：日均 IC（HAC 95% 置信区间）
ax.set_ylabel("Mean daily IC (HAC 95 % CI)")
# 显示文字：各案例、各正则化方法的日均 IC
ax.set_title("Mean daily IC by regularization family and case study")
ax.legend(frameon=False, fontsize=8, loc="best")
# 显示文字：分组柱形图显示各正则化方法的日均信息系数，每个案例一组，附 HAC 误差线，零处为水平参照线。
show_with_alt(
    fig,
    "Grouped bars of mean daily information coefficient by regularizer, one group per "
    "case study, with HAC error bars and a horizontal line at zero.",
)

# %% tags=[]
ridge_ols = reg_best.filter(pl.col("reg_family").is_in(["ridge", "ols"]))
ridge_ols_wide = ridge_ols.pivot(
    on="reg_family", index="short_name", values="ic_mean_daily"
).drop_nulls(["ridge", "ols"])
ridge_wins = ridge_ols_wide.filter(pl.col("ridge") >= pl.col("ols")).height
l1_cases = reg_best.filter(pl.col("reg_family").is_in(["lasso", "elastic_net"]))[
    "short_name"
].n_unique()
# 显示文字：在 **`{ridge_ols_wide.height}` 个可比案例中有 `{ridge_wins}` 个**的岭回归表现达到或超过 OLS。有 `{l1_cases}` 个案例具备完整的 Lasso 或弹性网络结果。大多数方法之间的点估计差异小于图示不确定性区间，因此正则化方法很少改变主要结论。
display(
    Markdown(
        f"Ridge matches or exceeds OLS in **{ridge_wins} of {ridge_ols_wide.height}** comparable "
        f"case studies. Complete Lasso or ElasticNet results are available for {l1_cases} case "
        "studies. Most family-to-family point-estimate shifts remain smaller than the displayed "
        "uncertainty intervals, so regularization choice rarely changes the primary conclusion."
    )
)

# %% [markdown] tags=[]
# <a id="ridge-regularization-path"></a>
#
# ### 岭回归的正则化路径
#
# 岭回归 $\alpha$ 增大时，日均 IC 如何变化？路径平坦表示特征矩阵的条件状况已经较好；显著峰值则提示存在较优的收缩强度。

# %% tags=[]
ridge_path = replace_with_chronological_hac(
    reg_df.filter(pl.col("reg_family") == "ridge")
    .with_columns(
        alpha=pl.col("config_name").str.extract(r"ridge_a([\d.e+]+)", 1).cast(pl.Float64),
    )
    .filter(pl.col("alpha").is_not_null())
    .sort(["case_study", "alpha"])
)

palette = [
    COLORS["blue"],
    COLORS["copper"],
    COLORS["amber"],
    COLORS["positive"],
    COLORS["negative"],
    COLORS["slate"],
    COLORS["amber_light"],
    COLORS["neutral"],
    COLORS["blue_light"],
]
ridge_markers = ["o", "s", "D", "^", "v", "P", "X", "*", "h"]
ridge_styles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-"]

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 5))
cs_list_sorted = sorted(ridge_path["case_study"].unique().to_list())
for i, cs in enumerate(cs_list_sorted):
    sub = ridge_path.filter(pl.col("case_study") == cs).sort("alpha")
    if sub.height < 2:
        continue
    a = sub["alpha"].to_numpy()
    ic = sub["ic_mean_daily"].to_numpy()
    lo = sub["ic_ci_lo"].to_numpy()
    hi = sub["ic_ci_hi"].to_numpy()
    color = palette[i % len(palette)]
    name = SHORT_NAMES.get(cs, cs)
    ax.fill_between(a, lo, hi, color=color, alpha=0.10)
    ax.plot(
        a,
        ic,
        marker=ridge_markers[i],
        linestyle=ridge_styles[i],
        color=color,
        label=name,
        linewidth=1.5,
        markersize=4,
        alpha=0.9,
    )

ax.set_xscale("log")
# 显示文字：岭回归 $\alpha$（对数刻度）
ax.set_xlabel(r"Ridge $\alpha$ (log scale)")
# 显示文字：日均 IC（HAC 95% 置信区间带）
ax.set_ylabel("Mean daily IC (HAC 95 % CI band)")
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
# 显示文字：各案例的日均 IC 随岭回归 alpha 的变化
ax.set_title("Mean daily IC against Ridge alpha, by case study")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
# 显示文字：横轴为对数刻度的岭回归 alpha，每个案例一条日均信息系数曲线，阴影为 HAC 区间，零处为水平参照线。
show_with_alt(
    fig,
    "Mean daily information coefficient against Ridge alpha on a log axis, one line per "
    "case study with a shaded HAC band, against a horizontal line at zero.",
)

# %% [markdown] tags=[]
# 置信区间让人看清路径弯曲程度的实际含义。表面最优点只有在变化相对不确定性足够大时才值得重视；这些面板中相邻的岭回归设置大多难以从统计上区分。

# %% [markdown] tags=[]
# <a id="4-persistence-and-stability"></a>
#
# ## 4. 持续性与稳定性
#
# 整个验证期的日均 IC 为正，仍可能只是少数几个表现很好的阶段所致。衡量持续性的主要方法，是对逐日 IC 取三个月滚动均值，跟踪排序质量随时间的变化。各案例覆盖的验证期不同，因此 ETF 与外汇的比较截取二者共有的验证期（书中图 11.8）。下面的各折 IC 和 ICIR 是辅助稳定性指标。

# %% tags=[]
fig, _ = plot_rolling_daily_ic(
    ["etfs", "fx_pairs"],
    window=63,
    common_window=True,
    selected_prediction_hashes={
        row["case_study"]: row["prediction_hash"]
        for row in rank1.filter(pl.col("case_study").is_in(["etfs", "fx_pairs"])).iter_rows(
            named=True
        )
    },
    title="63-day rolling daily IC for ETFs and FX",
)
# 显示文字：在 ETF 和外汇共同覆盖的验证期，绘制选定模型的 63 日滚动信息系数，并以零水平线为参照。
show_with_alt(
    fig,
    "Rolling 63-day information coefficient for the ETF and FX selected fits over their "
    "shared window, against a horizontal line at zero.",
)

# %% [markdown] tags=[]
# 滚动图检验全期平均是普遍持续，还是只集中于少数时期。这里两条路径都曾穿越零线，所以两者的全期均值都不能代表每一种验证期市场状态。结果均为验证估计：本章没有动用最终留出期。

# %% tags=[]
fold_df = collect_selected_fold_ic(rank1)
fold_summary = (
    fold_df.group_by(["case_study", "short_name"])
    .agg(
        n_folds=pl.col("ic").count(),
        mean=pl.col("ic").mean(),
        median=pl.col("ic").median(),
        std=pl.col("ic").std(),
        pct_positive=(pl.col("ic") > 0).mean(),
    )
    .sort("median", descending=True)
)
# 显示文字：主标签 IC 最高的线性配置：逐折 IC 汇总
print("Per-fold IC summary for the highest-IC linear config (primary label):")
fold_summary

# %% [markdown] tags=[]
# <a id="figure-per-fold-ic-distribution"></a>
#
# ### 各折 IC 分布图

# %% tags=[]
order = rank1.sort("ic_mean_daily", descending=True)["short_name"].to_list()
present = [c for c in order if c in fold_df["short_name"].unique().to_list()]

fig, ax = plt.subplots(figsize=(11, 4.5))
data = [fold_df.filter(pl.col("short_name") == cs)["ic"].to_numpy() for cs in present]
positions = np.arange(len(present))
ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
for i, arr in enumerate(data):
    if len(arr):
        ax.scatter(np.full(len(arr), i), arr, alpha=0.5, s=14, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_xticks(positions)
ax.set_xticklabels(present, rotation=30, ha="right")
# 显示文字：各折 Spearman IC
ax.set_ylabel("Per-fold Spearman IC")
# 显示文字：选定线性模型的各折 Spearman IC
ax.set_title("Per-fold Spearman IC of the selected linear fits")
# 显示文字：各折 Spearman 信息系数箱线图，每个案例一个箱体，上叠各折样本点，并画零水平线。
show_with_alt(
    fig,
    "Box plots of per-fold Spearman information coefficient, one box per case study with "
    "the individual folds overlaid as points, against a horizontal line at zero.",
)

# %% tags=[]
most_positive = fold_summary.sort("pct_positive", descending=True).row(0, named=True)
least_variable = fold_summary.sort("std").row(0, named=True)
# 显示文字：**`{most_positive['short_name']}`** 的正 IC 折占比最大（`{most_positive['pct_positive']:.0%}`），**`{least_variable['short_name']}`** 的折间标准差最小（`{least_variable['std']:.4f}`）。折数从 `{fold_summary['n_folds'].min()}` 到 `{fold_summary['n_folds'].max()}` 不等，箱线图用于诊断稳定性，不能视作精度相同的估计。
display(
    Markdown(
        f"**{most_positive['short_name']}** has the largest positive-fold share "
        f"({most_positive['pct_positive']:.0%}), while **{least_variable['short_name']}** has the "
        f"smallest fold-level standard deviation ({least_variable['std']:.4f}). Fold counts range "
        f"from {fold_summary['n_folds'].min()} to {fold_summary['n_folds'].max()}, so the boxplots "
        "are stability diagnostics rather than equal-precision estimates."
    )
)

# %% [markdown] tags=[]
# <a id="icir-cross-cs-bar"></a>
#
# ### 各案例 ICIR 柱形图
#
# 信息比率 $\text{ICIR} = |\overline{\text{IC}}| / \sigma(\text{IC})$ 是经稳定性调整的信号强度概括。每个案例只有少数几个折，估计所依赖的样本很少，因此须结合日均 IC 和分折分布解读，不宜单独评分。

# %% tags=[]
icir = fold_summary.with_columns(icir=(pl.col("mean").abs() / pl.col("std")).round(3)).sort(
    "icir", descending=True, nulls_last=True
)

fig, ax = plt.subplots(figsize=(9, 3.6))
y = np.arange(icir.height)
ax.barh(y, icir["icir"].to_numpy(), color=COLORS["blue"], alpha=0.9, height=0.55)
ax.set_yticks(y)
ax.set_yticklabels(icir["short_name"].to_list())
ax.invert_yaxis()
# 显示文字：ICIR（折间平均 IC 的绝对值／折间 IC 标准差）
ax.set_xlabel("ICIR (|mean fold IC| / fold standard deviation)")
# 显示文字：各案例选定线性模型的 ICIR
ax.set_title("ICIR of the selected linear fit, by case study")
# 显示文字：每个案例一根水平条表示 ICIR，即各折信息系数均值的绝对值除以折间标准差。
show_with_alt(
    fig,
    "Horizontal bars of ICIR, the absolute mean fold information coefficient divided by "
    "its fold standard deviation, one bar per case study.",
)

# %% tags=[]
icir_leader = icir.row(0, named=True)
# 显示文字：**`{icir_leader['short_name']}`** 的折间 ICIR 最大（`{icir_leader['icir']:.3f}`）。该估计只基于 `{icir_leader['n_folds']}` 折，因此仍只是稳定性的描述性诊断，无法取代日均 IC 的 HAC 置信区间。
display(
    Markdown(
        f"**{icir_leader['short_name']}** has the largest fold ICIR "
        f"({icir_leader['icir']:.3f}). With only "
        f"{icir_leader['n_folds']} folds for that estimate, ICIR remains a descriptive "
        "stability diagnostic and does not replace the daily HAC interval."
    )
)

# %% [markdown] tags=[]
# <a id="5-multi-label-horizon-and-metric-symmetry"></a>
#
# ## 5. 多标签预测期限与指标的双向比较

# %% [markdown] tags=[]
# <a id="5a-linear-ic-across-regression-labels-per-case-study"></a>
#
# ### 5a. 比较各案例不同回归标签的线性模型 IC
#
# 若干案例对不同回归预测期限训练了线性模型。对每个“案例 × 标签”，取所有完整配置中最高的日均 IC，在不同期限间比较，以诊断横截面信号如何随预测窗口变长而增强或减弱。


# %% tags=[]
def regression_labels(cs: str) -> list[str]:
    df = load_complete_metrics(cs)
    if df.is_empty():
        return []
    return [
        lbl
        for lbl in df["label"].unique().to_list()
        if lbl is not None
        and lbl.startswith("fwd_ret_")
        and "spot" not in lbl
        and "_win" not in lbl
        and "risk_adj" not in lbl
    ]


horizon_df = replace_with_chronological_hac(
    collect_complete_multi_label(CASE_STUDY_IDS, regression_labels)
)
report_name_only_ties(horizon_df, "Regression labels")
# 显示文字：每个“案例 × 回归标签”的最高 IC 完整线性配置：`{horizon_df.height}` 行
print(
    f"Highest-IC complete linear configuration per (case study, regression label): "
    f"{horizon_df.height} rows"
)
horizon_df.select(
    "short_name",
    "label",
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_ci_lo").round(4).alias("ci_lo"),
    pl.col("ic_ci_hi").round(4).alias("ci_hi"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
)

# %% tags=[]
HORIZON_DAYS = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1.0 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_3m": 63.0,
    "fwd_ret_1m_win": 21.0,
    "fwd_ret_risk_adj_5d": 5.0,
}

plot_horizon = horizon_df.with_columns(
    horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64),
).filter(pl.col("horizon_days").is_not_null())

multi_cs = (
    plot_horizon.group_by("short_name").len().filter(pl.col("len") >= 2)["short_name"].to_list()
)
plot_horizon = plot_horizon.filter(pl.col("short_name").is_in(multi_cs))

# %% tags=[]
if plot_horizon.height > 0:
    palette = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["amber"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
        COLORS["amber_light"],
        COLORS["neutral"],
    ]

# %% tags=[]
if plot_horizon.height > 0:
    fig, ax = plt.subplots(figsize=(10, 5))
    cs_sorted = sorted(plot_horizon["short_name"].unique().to_list())
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    for idx, cs in enumerate(cs_sorted):
        sub = plot_horizon.filter(pl.col("short_name") == cs).sort("horizon_days")
        if sub.height < 2:
            continue
        x = sub["horizon_days"].to_numpy()
        ic = sub["ic_mean_daily"].to_numpy()
        lo = sub["ic_ci_lo"].to_numpy()
        hi = sub["ic_ci_hi"].to_numpy()
        color = palette[idx % len(palette)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(
            x,
            ic,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            color=color,
            label=cs,
            linewidth=1.6,
            markersize=6,
            alpha=0.9,
        )
    ax.set_xscale("log")
    # 显示文字：预测期限（交易日，对数刻度）
    ax.set_xlabel("Horizon (trading days, log scale)")
    # 显示文字：日均 IC（HAC 95% 置信区间带）
    ax.set_ylabel("Mean daily IC (HAC 95 % CI band)")
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    # 显示文字：各案例日均 IC 随标签期限的变化
    ax.set_title("Mean daily IC against label horizon, by case study")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    # 显示文字：横轴按对数刻度表示标签期限（交易日），纵轴为日均信息系数，每个案例一条线，阴影为 HAC 区间带，零处为水平参照线。
    show_with_alt(
        fig,
        "Mean daily information coefficient against label horizon in trading days on a log "
        "axis, one line per case study with a shaded HAC band, against a horizontal line at "
        "zero.",
    )

# %% tags=[]
# 显示文字：期限比较覆盖了至少拥有两个可比回归标签的 **`{plot_horizon['short_name'].n_unique()}`** 个案例。不同面板中变动的方向和幅度不同，HAC 区间还显示，很多面板内部的期限排序仍不确定。每个期限对应不同的待估量，图中没有因为期限更长就把它视作更多观测。
display(
    Markdown(
        f"The horizon view covers **{plot_horizon['short_name'].n_unique()}** case studies with "
        "at least two comparable regression labels. Direction and magnitude vary by panel, and "
        "the HAC bands show that many within-panel orderings remain uncertain. Each horizon is a "
        "separate estimand; the chart does not treat a longer horizon as more observations."
    )
)

# %% [markdown] tags=[]
# <a id="5b-classification--regression-metric-symmetry"></a>
#
# ### 5b. 分类 ↔ 回归指标的双向比较
#
# 用连续收益标签训练的线性模型会给出回归得分；同一套建模方法也可用同一期限的二元涨跌标签训练。对于有二元方向标签的案例，可以从两个相互对应的方向提问：
#
# - **方向 A**：将分类模型的得分与*连续*收益计算 IC，检验方向分类器能否有效做*横截面排序*。登记库的 `task_type='classification'` 行中，该值记录为 `prediction_metrics.ic_mean_daily`。
# - **方向 B**：将回归模型得分与*二元*方向标签计算日均 AUC，检验连续回归得分能否用来做*横截面二分类*。登记库只为分类训练运行保存 AUC，因此这里用原始折外（OOF）预测现场计算。
#
# 仅考察同一期限下有一对回归标签和二元方向标签的案例。三元方向标签（如纳斯达克 100 的 `fwd_dir_15m`、加密资产的 `fwd_dir_8h_3c`）需要多分类 AUC，不在此小节范围内。

# %% tags=[]
# 从登记库发现可用标签，而非手工列清单。手写列表无法报告自身少了哪一项：第 12 章曾使用同一份常量列表，在 2026-07-31 恢复章节目录树时丢失了 `us_firm_characteristics`，之后还一直把缩短后的数量报告为完整覆盖。这里通过检查取值域并指明名称来排除三元标签，使跳过的原因也可见。
SYMMETRY_PAIRS, SYMMETRY_SKIPS = discover_symmetry_pairs(CASE_STUDY_IDS, FAMILY)
for line in SYMMETRY_SKIPS:
    print(f"  skipped {line}")
# 显示文字：在 `{len(SYMMETRY_PAIRS)}` 个案例中匹配到 `{sum((len(pairs) for pairs in SYMMETRY_PAIRS.values()))}` 对标签
print(
    f"{sum(len(pairs) for pairs in SYMMETRY_PAIRS.values())} matched label pairs across "
    f"{len(SYMMETRY_PAIRS)} case studies"
)


# %% tags=[]
def _load_binary_label(cs: str, dir_label: str) -> pl.DataFrame:
    # 中文说明
    # 载入一套标准的二元方向标签数据。
    """Load one canonical binary direction label surface."""
    p = get_case_study_dir(cs) / "labels" / f"{dir_label}.parquet"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p)
    return df.rename({dir_label: "y_dir"}).select("timestamp", "symbol", "y_dir")


# %% tags=[]
def _aligned_direction_scores(cs: str, reg_label: str, dir_label: str, best: dict) -> pl.DataFrame:
    # 中文说明
    # 将确切指定的回归预测产物与其二元标签连接。
    """Join one exact regression prediction artifact to its binary labels."""
    preds = load_predictions(
        cs,
        family=FAMILY,
        label=reg_label,
        config_name=best["config_name"],
        checkpoint_value=best["checkpoint_value"],
        split="validation",
    )
    if preds.height == 0:
        return pl.DataFrame()
    preds = preds.filter(pl.col("prediction_hash") == best["prediction_hash"])
    if preds.is_empty():
        raise RuntimeError(f"{cs}: selected regression prediction artifact is missing")
    dir_df = _load_binary_label(cs, dir_label)
    if dir_df.is_empty():
        return pl.DataFrame()

    # 统一时间戳和标的列的数据类型，供连接使用。
    if preds["timestamp"].dtype != dir_df["timestamp"].dtype:
        preds = preds.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
        dir_df = dir_df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    if preds["symbol"].dtype != dir_df["symbol"].dtype:
        preds = preds.with_columns(pl.col("symbol").cast(pl.Utf8))
        dir_df = dir_df.with_columns(pl.col("symbol").cast(pl.Utf8))

    return preds.join(dir_df, on=["timestamp", "symbol"], how="inner").filter(
        pl.col("y_dir").is_in([0, 1]) & pl.col("y_score").is_not_null()
    )


# %% tags=[]
def _mean_daily_auc(merged: pl.DataFrame) -> tuple[float, int] | None:
    # 中文说明
    # 对同时出现两种类别的日期计算 AUC，再对各日等权平均。
    """Compute unweighted mean daily AUC on dates containing both classes."""
    if merged.height == 0 or merged["y_dir"].n_unique() < 2:
        return None
    daily_auc = []
    for group in merged.sort("timestamp").partition_by("timestamp", maintain_order=True):
        if group["y_dir"].n_unique() < 2:
            continue
        daily_auc.append(roc_auc_score(group["y_dir"].to_numpy(), group["y_score"].to_numpy()))
    if not daily_auc:
        return None
    return float(np.mean(daily_auc)), len(daily_auc)


# %% tags=[]
def _direction_b_auc(cs: str, reg_label: str, dir_label: str) -> dict | None:
    # 中文说明
    # 从完整回归结果中选取 IC 最高的配置，用该配置的预测得分对照二元方向标签计算日均 AUC。
    """Highest-IC complete regression config to mean daily binary AUC."""
    reg_metrics = load_complete_metrics(cs, label=reg_label)
    if reg_metrics.is_empty():
        return None
    best = select_unique_best(reg_metrics, ["label"]).row(0, named=True)
    merged = _aligned_direction_scores(cs, reg_label, dir_label, best)
    auc_result = _mean_daily_auc(merged)
    if auc_result is None:
        return None
    auc, n_days = auc_result
    return {
        "case_study": cs,
        "short_name": SHORT_NAMES[cs],
        "reg_label": reg_label,
        "dir_label": dir_label,
        "reg_config": best["config_name"],
        "reg_ic_mean_daily": best["ic_mean_daily"],
        "reg_score_auc": auc,
        "n": merged.height,
        "n_days": n_days,
    }


# %% tags=[]
sym_rows = []
for cs, pairs in SYMMETRY_PAIRS.items():
    for reg_lbl, dir_lbl in pairs:
        # 方向 A：分类模型得分与连续收益计算 IC
        cls_metrics = load_complete_metrics(cs, label=dir_lbl)
        cls_ic = cls_ic_lo = cls_ic_hi = cls_t = None
        cls_config = None
        cls_auc = cls_auc_lo = cls_auc_hi = None
        if not cls_metrics.is_empty():
            cls_metrics = cls_metrics.filter(pl.col("ic_mean_daily").is_not_null())
            if not cls_metrics.is_empty():
                selected_cls = select_unique_best(cls_metrics, ["label"]).with_columns(
                    case_study=pl.lit(cs)
                )
                top = replace_with_chronological_hac(selected_cls, target_column="eval_actual").row(
                    0, named=True
                )
                cls_ic = top["ic_mean_daily"]
                cls_ic_lo = top.get("ic_ci_lo")
                cls_ic_hi = top.get("ic_ci_hi")
                cls_t = top.get("ic_t_hac")
                cls_config = top["config_name"]
                # 分类器对自身方向标签的 AUC，对应书中“Native AUC”一列。它与上方 IC 位于同一条 prediction_metrics 记录中；直到 2026-09-18，METRICS_QUERY 才开始选取这个字段。在此之前，本笔记本发布的表格无法由自己的输出复现。
                cls_auc = top.get("auc_mean_daily")
                cls_auc_lo = top.get("auc_ci_lo")
                cls_auc_hi = top.get("auc_ci_hi")
        # 方向 B：回归模型得分与二元涨跌方向计算 AUC
        b = _direction_b_auc(cs, reg_lbl, dir_lbl)
        sym_rows.append(
            {
                "short_name": SHORT_NAMES[cs],
                "reg_label": reg_lbl,
                "dir_label": dir_lbl,
                "cls_config": cls_config,
                "cls_score_ic": cls_ic,
                "cls_score_ic_lo": cls_ic_lo,
                "cls_score_ic_hi": cls_ic_hi,
                "cls_score_ic_t": cls_t,
                "cls_score_auc": cls_auc,
                "cls_score_auc_lo": cls_auc_lo,
                "cls_score_auc_hi": cls_auc_hi,
                "reg_config": (b or {}).get("reg_config"),
                "reg_score_auc": (b or {}).get("reg_score_auc"),
                "n_b": (b or {}).get("n"),
                "n_b_days": (b or {}).get("n_days"),
            }
        )


# %% tags=[]

# 要明确定义完整的表结构，不能只给 schema_overrides。如果所有声明的标签对都被跳过，或该登记库内这个模型族根本没有分类运行，发现过程合理地可以返回空集。若用空列表和部分类型覆盖建立数据框，连字符串列都不会有，下方查询就会抛出 ColumnNotFoundError，读者看不到本节本要输出的跳过原因。结构正确的空数据框可以正常显示为空表，那才是正确答案。
sym_df = pl.DataFrame(sym_rows, schema=SYMMETRY_TABLE_SCHEMA)
# 显示文字：原生 AUC（分类得分对自身标签）、方向 A（分类得分计算 IC）及方向 B（回归得分计算 AUC）：
print(
    "Native AUC (classification score on its own label), Direction A (classification "
    "score to IC) and Direction B (regression score to AUC):"
)
sym_df.select(
    "short_name",
    "reg_label",
    "dir_label",
    pl.col("cls_score_auc").round(4).alias("native_auc"),
    pl.col("cls_score_auc_lo").round(4).alias("native_lo"),
    pl.col("cls_score_auc_hi").round(4).alias("native_hi"),
    pl.col("cls_score_ic").round(4).alias("A_ic"),
    pl.col("cls_score_ic_lo").round(4).alias("A_lo"),
    pl.col("cls_score_ic_hi").round(4).alias("A_hi"),
    pl.col("cls_score_ic_t").round(2).alias("A_t"),
    pl.col("reg_score_auc").round(4).alias("B_auc"),
    "n_b_days",
)

# %% [markdown] tags=[]
# <a id="figure-direction-a-and-direction-b-side-by-side"></a>
#
# ### 图解方向 A 与方向 B 的并排对照

# %% tags=[]
if sym_df.is_empty():
    raise RuntimeError(
        "no declared regression/direction pair qualified, so there is nothing to compare. "
        f"Skipped: {'; '.join(SYMMETRY_SKIPS) or 'nothing'}"
    )

fig, axes = plt.subplots(1, 2, figsize=(13, 4.0))
labels_y = [f"{r['short_name']} · {r['dir_label']}" for r in sym_df.iter_rows(named=True)]
y = np.arange(sym_df.height)

# 图（a）：方向 A，分类得分与连续收益之间的 IC
ax = axes[0]
ic = sym_df["cls_score_ic"].to_numpy()
lo = sym_df["cls_score_ic_lo"].to_numpy()
hi = sym_df["cls_score_ic_hi"].to_numpy()
ax.errorbar(
    ic,
    y,
    xerr=[ic - lo, hi - ic],
    fmt="o",
    color=COLORS["blue"],
    capsize=3,
    lw=1,
)
ax.axvline(0, color=COLORS["neutral"], lw=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(labels_y)
ax.invert_yaxis()
# 显示文字：日均 IC（HAC 95% 置信区间）
ax.set_xlabel("Mean daily IC (HAC 95 % CI)")
# 显示文字：分类得分与连续收益
ax.set_title("Classification score against the continuous return")

# 图（b）：方向 B，回归得分与二元方向之间的 AUC
ax = axes[1]
auc = sym_df["reg_score_auc"].to_numpy()
ax.scatter(auc, y, color=COLORS["copper"], s=60, zorder=3)
ax.axvline(0.5, color=COLORS["neutral"], lw=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels([])
ax.invert_yaxis()
# 显示文字：日均 AUC（回归得分）
ax.set_xlabel("Mean daily AUC (regression score)")
# 显示文字：回归得分与二元方向
ax.set_title("Regression score against the binary direction")
ax.set_xlim(0.47, 0.53)

# 显示文字：两幅图共用同一排案例标签。左图为分类得分相对于连续收益的日均信息系数，附 HAC 误差线和零参照线。右图为回归得分相对于二元方向的日均 AUC，以二分之一为参照。
show_with_alt(
    fig,
    "Two panels sharing one row of case-study labels. Left: the classification score's "
    "mean daily information coefficient against the continuous return, with HAC error "
    "bars and a line at zero. Right: the regression score's mean daily AUC against the "
    "binary direction, with a line at one half.",
)

# %% tags=[]
direction_a_clear = sym_df.filter((pl.col("cls_score_ic_lo") > 0) | (pl.col("cls_score_ic_hi") < 0))
max_auc_gap = float((sym_df["reg_score_auc"] - 0.5).abs().max())
# 显示文字：**`{sym_df.height}` 项比较中有 `{direction_a_clear.height}` 项**的方向 A HAC 区间不含零。同一批标签对上，方向 B 的日均 AUC 与随机水平的距离始终不超过 **`{max_auc_gap:.3f}`**。因此，横截面秩相关不能简单等同为区分涨跌二类的能力。第 16 章的等权基准使用预测排名，而关心方向的分类器仍能帮助构建多空组合。
display(
    Markdown(
        f"Direction A's HAC interval excludes zero in **{direction_a_clear.height} of "
        f"{sym_df.height}** comparisons. Direction B's mean daily AUC remains within "
        f"**{max_auc_gap:.3f}** of chance across the same pairs. Cross-sectional rank "
        "correlation "
        "therefore does not collapse to binary-direction discrimination. The Ch16 equal-weight "
        "baseline uses ranked predictions, while direction-aware classifiers can still inform "
        "long-short construction."
    )
)

# %% [markdown] tags=[]
# <a id="6-coefficient-analysis"></a>
#
# ## 6. 系数分析
#
# 线性训练流水线在相应训练运行的 `models/` 目录下为每折保存已拟合的流水线。下文从这些模型读取系数。保存的预处理器先插补、再缩放，并保留特征顺序，因而结果是标准化特征的系数，可在同一拟合内跨特征比较。
#
# 模型由训练时的 scikit-learn 版本序列化，而其版本早于运行本篇的版本，故反序列化时每折都会出现一次 `InconsistentVersionWarning`。加载器只抑制这项警告，因为它仅读取 `coef_` 和 `feature_names`，从不调用 `predict`；一个数组属性和一组字符串可以跨过该警告所说的版本差异。若系数个数与特征名数不再一致，就抛出异常，不能勉强读取。


# %% tags=[]
def load_coefficients(cs: str, training_hash: str, config_name: str) -> pl.DataFrame | None:
    # 中文说明
    # 读取登记库跟踪的一次训练运行中各折的系数。
    #
    # 每行对应一个“折 × 特征”。若该次运行未保存各折模型，则返回 None；仅包含预测集的运行日志便属于这种情况。
    """Read the per-fold coefficients of one registry-tracked training run.

    One row per (fold, feature). Returns None when the run kept no fold models, which is
    what a run log holding only prediction sets looks like.
    """
    models_dir = get_case_study_dir(cs) / "run_log" / "training" / training_hash / "models"
    fold_paths = sorted(models_dir.glob("fold_*.joblib")) if models_dir.exists() else []
    rows = []
    for fold_path in fold_paths:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=InconsistentVersionWarning, module="sklearn.base"
            )
            payload = joblib.load(fold_path)
        names = list(payload["feature_names"])
        coef = np.asarray(payload["model"].coef_, dtype=float).ravel()
        if coef.size != len(names):
            raise RuntimeError(
                f"{cs} {training_hash}: {fold_path.name} has {coef.size} coefficients against "
                f"{len(names)} feature names. The stored preprocessor changed the column set, "
                "so the two cannot be paired."
            )
        fold = int(fold_path.stem.removeprefix("fold_"))
        rows.extend(
            {"fold": fold, "feature": name, "coefficient": float(value), "config_name": config_name}
            for name, value in zip(names, coef, strict=True)
        )
    if not rows:
        return None
    return pl.DataFrame(
        rows,
        schema={
            "fold": pl.Int64,
            "feature": pl.Utf8,
            "coefficient": pl.Float64,
            "config_name": pl.Utf8,
        },
    )


# %% [markdown] tags=[]
# <a id="6a-sign-consistency-across-folds"></a>
#
# ### 6a. 各折系数符号的一致性
#
# 对每个案例主标签上 IC 最高的线性配置，符号一致性是该特征各非零系数折中同一符号所占的比例。正则化可能将许多系数压到零，零没有正负号，因此计算时应排除零系数折；若某特征在每折都为零，整个特征就不参与统计。若把零也算作一致，最少选择特征的模型反而可能排为全表最稳定。归零程度由第 6b 节分析。`n_active` 给出参与取均值的特征数，`SIGN_STABLE_MIN` 为特征被视为符号稳定所需达到的一致性阈值。

# %% tags=[]
ZERO_TOL = 1e-10
SIGN_STABLE_MIN = 0.8

sign_rows = []
for row in rank1.iter_rows(named=True):
    cs = row["case_study"]
    cfg = row["config_name"]
    coef_df = load_coefficients(cs, row["training_hash"], cfg)
    if coef_df is None:
        continue
    coefs = coef_df.filter(pl.col("config_name") == cfg)
    if coefs.is_empty():
        continue
    stats = (
        coefs.group_by("feature")
        .agg(
            n_pos=(pl.col("coefficient") > ZERO_TOL).sum(),
            n_neg=(pl.col("coefficient") < -ZERO_TOL).sum(),
            n_folds=pl.col("coefficient").count(),
        )
        .with_columns(n_signed=pl.col("n_pos") + pl.col("n_neg"))
    )
    active = stats.filter(pl.col("n_signed") > 0).with_columns(
        consistency=pl.max_horizontal("n_pos", "n_neg") / pl.col("n_signed"),
    )
    if active.is_empty():
        continue
    sign_rows.append(
        {
            "short_name": row["short_name"],
            "config_name": cfg,
            "n_features": stats.height,
            "n_active": active.height,
            "mean_consistency": float(active["consistency"].mean()),
            "pct_active_sign_stable": float(
                (active["consistency"] >= SIGN_STABLE_MIN).mean() * 100
            ),
        }
    )

sign_df = pl.DataFrame(
    sign_rows,
    schema={
        "short_name": pl.Utf8,
        "config_name": pl.Utf8,
        "n_features": pl.Int64,
        "n_active": pl.Int64,
        "mean_consistency": pl.Float64,
        "pct_active_sign_stable": pl.Float64,
    },
).sort("mean_consistency", descending=True)
# 显示文字：主标签上 IC 最高的线性配置：系数符号一致性
print("Coefficient sign consistency for the highest-IC linear configuration (primary label):")
sign_df

# %% tags=[]
if sign_df.is_empty():
    # 显示文字：无法绘图：本运行日志内，入选线性模型均未保存各折模型，因此没有系数可用于统计符号。
    display(
        Markdown(
            "No chart: no selected linear fit in this run log has stored fold models, so "
            "there are no coefficients to count signs over."
        )
    )
else:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    plot_sign = sign_df.sort("mean_consistency", descending=True)
    y = np.arange(plot_sign.height)
    ax.barh(
        y,
        plot_sign["mean_consistency"].to_numpy(),
        color=COLORS["blue"],
        alpha=0.9,
        height=0.5,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(plot_sign["short_name"].to_list())
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.axvline(SIGN_STABLE_MIN, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    # 显示文字：对拟合中实际非零的特征求平均符号一致性
    ax.set_xlabel("Mean sign consistency over a fit's active features")
    # 显示文字：入选线性模型的符号一致性
    ax.set_title("Sign consistency of the selected linear fits")
    # 显示文字：每个案例一根水平条，显示各折系数的平均符号一致性；虚线为判定符号稳定的阈值。
    show_with_alt(
        fig,
        "Horizontal bars of mean fold-level coefficient sign consistency, one per case "
        "study, against a dashed line at the sign-stable threshold.",
    )

# %% tags=[]
# 两个分支都进行计数，使末尾的结论在数量为零时明确报告零，而非引用不存在的变量名称。
stable_sign_count = sign_df.filter(pl.col("mean_consistency") >= SIGN_STABLE_MIN).height
if sign_df.is_empty():
    # 显示文字：本运行日志内，入选线性模型均未保存各折模型，因此无法据此测量符号一致性。诊断需要读取训练流水线保存的各折模型中的系数，而只有预测集的日志并不包含它们。
    display(
        Markdown(
            "No selected linear fit has stored fold models in this run log, so sign "
            "consistency cannot be measured here. The diagnostic reads the coefficients out "
            "of the per-fold models the training pipeline saves, which a run log holding "
            "only prediction sets does not carry."
        )
    )
else:
    sign_leader = sign_df.row(0, named=True)
    # 显示文字：只在每个模型保留下来的非零特征中取平均，**`{sign_df.height}` 个入选拟合中有 `{stable_sign_count}` 个**的平均符号一致性达到 `{SIGN_STABLE_MIN:.1f}`。最高的是 **`{sign_leader['short_name']}`**，为 `{sign_leader['mean_consistency']:.2f}`。符号稳定与预测排序是两类诊断；系数方向稳定，本身不足以证明样本外 IC 非零。
    display(
        Markdown(
            f"Mean sign consistency reaches {SIGN_STABLE_MIN:.1f} in **{stable_sign_count} of "
            f"{sign_df.height}** selected fits, taken over the features each fit leaves "
            f"non-zero. **{sign_leader['short_name']}** is highest at "
            f"{sign_leader['mean_consistency']:.2f}. Sign stability and predictive ranking are "
            "different diagnostics: a stable coefficient direction does not by itself establish "
            "a nonzero out-of-sample IC."
        )
    )

# %% [markdown] tags=[]
# <a id="6b-lasso-sparsity"></a>
#
# ### 6b. Lasso 稀疏性
#
# Lasso 会使部分系数精确归零。每个案例中零系数的占比，反映 Lasso 家族在 IC 最高的 $\alpha$ 设置下筛去特征的力度。

# %% tags=[]
sparsity_rows = []
for cs in CASE_STUDY_IDS:
    label = PRIMARY_LABELS.get(cs)
    if label is None:
        continue
    lasso_metrics = load_complete_metrics(cs, label=label).filter(
        pl.col("config_name").str.starts_with("lasso")
    )
    if lasso_metrics.is_empty():
        continue
    lasso_selected = select_unique_best(lasso_metrics, ["label"]).row(0, named=True)
    lasso_config = lasso_selected["config_name"]
    lasso = load_coefficients(cs, lasso_selected["training_hash"], lasso_config)
    if lasso is None:
        continue
    n_total = lasso.height
    n_zero = lasso.filter(pl.col("coefficient").abs() <= ZERO_TOL).height
    always_zero = (
        lasso.group_by("feature")
        .agg(all_zero=(pl.col("coefficient").abs() <= ZERO_TOL).all())
        .filter(pl.col("all_zero"))
        .height
    )
    n_features = lasso["feature"].n_unique()
    sparsity_rows.append(
        {
            "short_name": SHORT_NAMES[cs],
            "config_name": lasso_config,
            "n_features": n_features,
            "zero_fraction": round(n_zero / n_total, 3),
            "features_always_zero": always_zero,
            "pct_always_zero": round(always_zero / n_features * 100, 1),
        }
    )


# %% tags=[]
sparsity_df = pl.DataFrame(
    sparsity_rows,
    schema={
        "short_name": pl.Utf8,
        "config_name": pl.Utf8,
        "n_features": pl.Int64,
        "zero_fraction": pl.Float64,
        "features_always_zero": pl.Int64,
        "pct_always_zero": pl.Float64,
    },
)
sparsity_df = sparsity_df.sort("zero_fraction", descending=True)
# 显示文字：各案例的 Lasso 稀疏性（取 Lasso 的 IC 最高时的 $\alpha$）：
print("Lasso sparsity per case study (at the highest-IC Lasso $\\alpha$):")
sparsity_df

# %% tags=[]
if sparsity_df.is_empty():
    # 显示文字：这份运行日志中，没有任何案例同时具备主标签上完整的 Lasso 结果和已保存的系数产物，因此无法比较。稀疏度须从系数本身读取，登记库中其他指标不能替代。
    display(
        Markdown(
            "No case study in this run log pairs a complete Lasso result on its primary label "
            "with a stored coefficient artifact, so there is nothing to compare here. Sparsity "
            "is read off the coefficients themselves, not off any metric the registry holds."
        )
    )
else:
    sparsest = sparsity_df.row(0, named=True)
    # 显示文字：**`{sparsity_df.height}`** 个案例提供 IC 最高且完整的 Lasso 系数产物。**`{sparsest['short_name']}`** 最稀疏：“系数 × 折”单元格中有 `{sparsest['zero_fraction']:.1%}` 为零，且 `{sparsest['pct_always_zero']:.1f}`% 的特征在每一折都为零。此处每个案例只取一个入选的 Lasso 配置，没有混合全部 alpha。
    display(
        Markdown(
            f"Complete highest-IC Lasso coefficient artifacts are available for "
            f"**{sparsity_df.height}** case studies. **{sparsest['short_name']}** is sparsest: "
            f"{sparsest['zero_fraction']:.1%} of coefficient-by-fold cells are zero, while "
            f"{sparsest['pct_always_zero']:.1f}% of features are zero in every fold. This "
            "comparison uses one selected Lasso configuration per case study rather than "
            "pooling all alphas."
        )
    )

# %% [markdown] tags=[]
# <a id="6c-top-n-feature-overlap-across-case-studies"></a>
#
# ### 6c. 各案例前 N 个特征的重合度
#
# 各案例的线性信号是否由相同的特征驱动，还是各自有不同的来源？对于每个案例在主标签上 IC 最高的线性配置，我们按各特征在各折的系数绝对值均值排序，取前 `TOP_N` 个，对这些集合两两计算 Jaccard 重合度。
#
# 重合度低有两种解释，单看矩阵分不清：可能是在共享特征库中选出了不同特征，也可能是两个库本来就几乎没有交集。热力图下方报告特征库重合最多的那对面板共有多少个特征名，由此可区分这两种情况。

# %% tags=[]
TOP_N = 10
top_features: dict[str, set[str]] = {}
# 记录每个模型可供选择的特征库，便于将下方重合度与两面板全部共同名称数对照。
panel_features: dict[str, set[str]] = {}
for row in rank1.iter_rows(named=True):
    cs = row["case_study"]
    cfg = row["config_name"]
    coef_df = load_coefficients(cs, row["training_hash"], cfg)
    if coef_df is None:
        continue
    coefs = coef_df.filter(pl.col("config_name") == cfg)
    if coefs.is_empty():
        continue
    feature_score = (
        coefs.group_by("feature")
        .agg(score=pl.col("coefficient").abs().mean())
        # 若模型将大部分特征归零，会有数十个特征并列为零；直接使用 `head` 会按 group_by 碰巧返回的次序，将名单余位用这些零系数特征填满。
        .filter(pl.col("score") > ZERO_TOL)
        .sort("score", descending=True)
        .head(TOP_N)
    )
    if feature_score.is_empty():
        continue
    top_features[row["short_name"]] = set(feature_score["feature"].to_list())
    panel_features[row["short_name"]] = set(coefs["feature"].unique().to_list())

# 显示文字：已从 `{len(top_features)}` 个案例收集各自排名前 `{TOP_N}` 的特征集合。
print(f"Top-{TOP_N} feature sets collected for {len(top_features)} case studies.")


# %% tags=[]
def jaccard(a: set, b: set) -> float:
    # 中文说明
    # 计算两个非空特征集合的 Jaccard 重合度。
    """Return Jaccard overlap for two nonempty feature sets."""
    if not a or not b:
        return float("nan")
    return len(a & b) / len(a | b)


cs_names = sorted(top_features.keys())
J = np.full((len(cs_names), len(cs_names)), np.nan)
for i, a in enumerate(cs_names):
    for j, b in enumerate(cs_names):
        if i == j:
            J[i, j] = 1.0
        else:
            J[i, j] = jaccard(top_features[a], top_features[b])

# %% tags=[]
if not cs_names:
    # 显示文字：无法绘图：入选的线性模型都未提供主要特征集合，因此没有可绘制的重合度矩阵。
    display(
        Markdown(
            "No chart: no selected linear fit contributed a top feature set, so there is no "
            "overlap matrix to draw."
        )
    )
else:
    fig, ax = plt.subplots(figsize=(7, 6))
    overlap_cmap = LinearSegmentedColormap.from_list(
        "ml4t_overlap", [COLORS["bg_light"], COLORS["blue_light"], COLORS["blue"]]
    )
    im = ax.imshow(J, cmap=overlap_cmap, vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(cs_names)))
    ax.set_yticks(np.arange(len(cs_names)))
    ax.set_xticklabels(cs_names, rotation=40, ha="right")
    ax.set_yticklabels(cs_names)
    for i in range(len(cs_names)):
        for j in range(len(cs_names)):
            v = J[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if v > 0.5 else COLORS["blue"],
                )
    # 显示文字：各面板对排名前 `{TOP_N}` 的特征重合度
    ax.set_title(f"Overlap of each panel pair's top-{TOP_N} features")
    colorbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    # 显示文字：Jaccard 重合度
    colorbar.set_label("Jaccard overlap")
    # 显示文字：对称热力图显示各案例主要系数特征的两两 Jaccard 重合度，在每个格子标注数值；标题说明各集合纳入多少个特征。
    show_with_alt(
        fig,
        "Symmetric heatmap of the pairwise Jaccard overlap between each pair of case "
        "studies' leading coefficient features, each cell labelled with its value. The "
        "title names how many features each set holds.",
    )

# %% tags=[]
off_diagonal = J[~np.eye(len(cs_names), dtype=bool)]
# 重合度描述两个面板之间的关系，因此至少需要两个集合。如果仅有一个或一个也没有，非对角线为空，就不存在最大值。此时应明确报告无法计算。
has_overlap = bool(off_diagonal.size) and bool(np.isfinite(off_diagonal).any())
max_overlap = float(np.nanmax(off_diagonal)) if has_overlap else float("nan")
overlap_phrase = (
    f"only {max_overlap:.2f}"
    if has_overlap
    else "unavailable, because fewer than two panels contributed a feature set"
)
# 记录特征库重合最多的一对面板共有多少个特征名。如果两个库根本没有共同特征，那么即使前 N 项重合为零，也说明不了它们的选择偏好。
shared_library = [
    (len(panel_features[a] & panel_features[b]), a, b)
    for index, a in enumerate(cs_names)
    for b in cs_names[index + 1 :]
]
most_shared = max(shared_library) if shared_library else (0, "", "")
if has_overlap:
    if most_shared[0] > 0:
        _shared_pair_overlap = jaccard(top_features[most_shared[1]], top_features[most_shared[2]])
        _library_note = (
            f"The two panels with the most library in common are **{most_shared[1]}** and "
            f"**{most_shared[2]}**, sharing {most_shared[0]} feature names; their leading "
            f"sets overlap at {_shared_pair_overlap:.2f}. Read that number rather than the "
            "maximum above when asking whether the panels select differently: two panels "
            "with no shared library cannot agree on a leading feature whatever their fits "
            "do."
        )
    else:
        _library_note = (
            "No two panels share a feature name here, so this overlap is a statement about "
            "the libraries rather than about what each fit selected from them."
        )
    # 显示文字：非对角线中，前 `{TOP_N}` 个特征集合最大的 Jaccard 重合度为 **`{max_overlap:.2f}`**。
    display(
        Markdown(
            f"The largest off-diagonal top-{TOP_N} Jaccard overlap is **{max_overlap:.2f}**. "
            + _library_note
        )
    )
else:
    # 显示文字：此处提供前 `{TOP_N}` 个特征集合的案例不足两个，无法报告跨面板重合度。比较需要至少两个保存了系数的入选模型。
    display(
        Markdown(
            f"Fewer than two case studies contributed a top-{TOP_N} feature set here, so there "
            "is no cross-panel overlap to report. The comparison needs two selected fits with "
            "stored coefficients."
        )
    )

# %% [markdown] tags=[]
# <a id="7-cross-cs-takeaways"></a>
#
# ## 7. 跨案例要点
#
# **下一章**：第 12 章将梯度提升和表格深度学习纳入比较，
# 第 13 章则加入时序深度学习。


# %% [markdown] tags=[]
# 所谓面板特异性，是说两个面板的表现不同，不能根据一个面板得出。如果重合度无法计算，末尾要点仍会报告能取得的符号一致性，并说明缺少比较，避免对缺半边的数据强作结论。

# %% tags=[]
coefficient_takeaway = (
    f"**Coefficient behavior is panel-specific:** {stable_sign_count} selected fits clear "
    f"{SIGN_STABLE_MIN:.1f} mean sign consistency, and the largest top-{TOP_N} cross-panel "
    f"feature overlap is "
    f"{overlap_phrase}."
    if has_overlap
    else f"**Coefficient behavior across panels is not established here:** "
    f"{stable_sign_count} selected fits clear {SIGN_STABLE_MIN:.1f} mean sign consistency, "
    f"but the top-{TOP_N} "
    f"cross-panel feature overlap is {overlap_phrase}, so whether the panels draw on "
    "different features is not something this run can say."
)

# %% tags=[]
# 显示文字：- **主标签的证据仅集中在部分案例：** `{rank1.height}` 项完整线性模型结果中，有 `{significant.height}` 项的 HAC 区间不含零。
# - **岭回归是稳健的基准：** 在 `{ridge_ols_wide.height}` 个可比面板中有 `{ridge_wins}` 个达到或超过 OLS，而多数差异相对于不确定性仍较小。
# - **折间稳定性须结合样本量：** `{icir_leader['short_name']}` 的 ICIR 最高，但只用 `{icir_leader['n_folds']}` 折估计。
# - **排序和方向判别不对称：** 在受检标签对中，回归得分的日均 AUC 与随机水平的距离始终不超过 `{max_auc_gap:.3f}`。
# - `{coefficient_takeaway}`
display(
    Markdown(
        f"- **Primary-label evidence is selective:** {significant.height} of {rank1.height} "
        "complete linear results have HAC intervals that exclude zero.\n"
        f"- **Ridge is a durable baseline:** it matches or exceeds OLS in {ridge_wins} of "
        f"{ridge_ols_wide.height} comparable panels, while most differences remain small relative "
        "to uncertainty.\n"
        f"- **Fold stability needs context:** {icir_leader['short_name']} leads ICIR, but its "
        f"estimate uses only {icir_leader['n_folds']} folds.\n"
        f"- **Ranking and direction are not symmetric:** regression-score mean daily AUC stays "
        f"within {max_auc_gap:.3f} of chance in the tested pairs.\n"
        f"- {coefficient_takeaway}"
    )
)
