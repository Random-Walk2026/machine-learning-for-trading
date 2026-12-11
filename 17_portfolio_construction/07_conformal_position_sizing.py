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
# <a id="conformal-prediction-position-sizing-two-case-studies"></a>
#
# # 用保形预测决定仓位：两个案例
#
# **Docker 镜像**：`ml4t`
#
# 本篇使用 ETF（`fwd_ret_21d`）和 CME 期货（`fwd_ret_5d`）已登记的向前滚动验证预测，按不确定性决定仓位。在相同的前 K 名标的上比较三种配置：等权、按保形区间宽度加权（$w_i \propto 1/\Delta_i$），以及按得分加权（对正得分使用 $w_i \propto \hat y_i$）。
#
# **学习目标**：
# - 仅使用来自严格较早日期、且已按预测期限剔除重叠的验证残差，逐标的计算 Mondrian 拆分式保形预测区间宽度
# - 通过区间宽度的倒数将宽度转换为仓位
# - 在相同预测面板上比较前 K 名标的的不确定性加权、得分加权与等权配置
# - 识别按不确定性配置仓位在何种情况下有益或有害
#
# **书中对应内容**：第 17 章第 17.4 节“定义基准配置方法”
#
# **先修内容**：`02_mean_variance_optimization`；第 11 章的保形预测
# （`06_conformal_prediction`）；ETF 和 CME 期货案例已登记的 GBM 预测。

# %%
# 中文说明
# 在已登记的梯度提升模型（GBM）预测上比较按保形区间、得分和等权配置仓位。
"""Compare conformal, score, and equal-weight sizing on registered GBM predictions."""

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.evaluation.portfolio_analysis import annual_return, max_drawdown
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio
from ml4t.diagnostic.metrics.ic_inference import compute_ic_hac_stats
from ml4t.diagnostic.signal.signal_ic import extract_signal_ic_series

from utils.paths import get_case_study_dir, registry_readonly_uri
from utils.style import COLORS, FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
# 生产配置的默认值；在持续集成测试中由 Papermill 覆盖
CONFORMAL_ALPHA = 0.20  # 80% 预测区间
TOP_K_ETF = 20  # 组合中的 ETF 数量
TOP_K_CME = 10  # 组合中的 CME 期货品种数
HORIZON_ETF = 21  # fwd_ret_21d → 不重叠调仓日间隔 21 个交易日
HORIZON_CME = 5  # fwd_ret_5d → 间隔 5 个交易日
TRADING_DAYS_PER_YEAR = 252

# %% [markdown]
# <a id="1-the-conformal-to-confidence-transform"></a>
#
# ## 1. 将保形区间转化为置信度
#
# 保形预测给出区间 $[\hat{y}_i - q, \hat{y}_i + q]$，宽度 $2q$ 反映模型不确定性。本例只使用严格早于决策时间、且按标签期限保留隔离期的校准样本。某标的的区间较窄，表示该模型过去在它身上的残差较不分散；我们仅以此作为置信度代理，不能据此保证未来覆盖率。
#
# 在时点 $t$ 从前 $K$ 名标的中配置时，标的 $i$ 的置信度加权仓位为：
#
# $$w_{i,t}^{conf} = \frac{1 / \Delta_{i,t}}{\sum_{j \in \text{top-}K} 1 / \Delta_{j,t}}$$
#
# 其中 $\Delta_{i,t}$ 是单个标的的区间宽度。为使 $\Delta_i$ 在横截面上有差异，采用 **Mondrian 分组拆分式保形校准**：对每一折 $k$，根据在折 $k$ 开始前已能观察到前瞻收益标签的残差，为各标的分别计算保形分位数 $q_i$。过去残差较宽的标的会得到更大的 $\Delta_i$，因而权重更低。

# %% [markdown]
# <a id="2-load-registered-predictions"></a>
#
# ## 2. 读取已登记的预测
#
# 从各案例的登记库中加载记录 IC 最高的 GBM 验证预测集。在发布核验时，`ML4T_OUTPUT_DIR` 指向不可变的教学登记库覆盖层；读者可省略此项，以本地运行日志为准。

# %% [markdown]
# 两个面板的实体列都叫 `symbol`。这是预测产物的约定，不取决于案例原始字段名：CME 期货的标签和特征里，实体列称为 `product`；训练程序记录预测集时，会把同一批品种根代码（`ES`、`CL`、`6E` 等）写入 `symbol`。
#
# 按登记库中的验证 IC 选模，因此下面所有测量都以这一步选择为条件，不能当成最终留出集的估计。

# %%
REGISTRY_ROOTS = {
    "etfs": get_case_study_dir("etfs", create=False) / "run_log",
    "cme_futures": get_case_study_dir("cme_futures", create=False) / "run_log",
}

BEST_GBM = {
    "etfs": {"label": "fwd_ret_21d", "id_col": "symbol"},
    "cme_futures": {"label": "fwd_ret_5d", "id_col": "symbol"},
}

# %% [markdown]
# 以只读模式打开登记库，防止本篇写入属于各案例的登记记录。查询先排除存在退化折的预测集，再按逐日汇总的 IC 排名。


# %%
def resolve_best_prediction(case_study: str, label: str) -> dict[str, str | float]:
    # 中文说明
    # 找出验证 IC 最高的 GBM 预测集，不写入登记库。
    """Resolve the top validation GBM prediction set without writing to the registry."""
    registry = REGISTRY_ROOTS[case_study] / "registry.db"
    connection = sqlite3.connect(registry_readonly_uri(registry), uri=True)
    try:
        metric_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(prediction_metrics)")
        }
        ic_expr = (
            "COALESCE(pm.ic_mean_daily, pm.ic_mean)"
            if "ic_mean_daily" in metric_columns
            else "pm.ic_mean"
        )
        row = connection.execute(
            f"""
            SELECT p.prediction_hash, t.config_name, {ic_expr} AS ic_mean
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE t.family = 'gbm' AND t.label = ? AND p.split = 'validation'
              AND {ic_expr} IS NOT NULL
              AND p.prediction_hash NOT IN
                  (SELECT prediction_hash FROM fold_metrics WHERE ic IS NULL)
            ORDER BY ic_mean DESC LIMIT 1
            """,
            (label,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise RuntimeError(f"No eligible GBM validation predictions for {case_study}/{label}")
    return {"prediction_hash": row[0], "config_name": row[1], "ic_mean": float(row[2])}


# %%
for _case_study, _config in BEST_GBM.items():
    _best = resolve_best_prediction(_case_study, _config["label"])
    _config.update(_best)
    # 显示文字：`{_case_study}`：验证 GBM `{_best['config_name']}`（`{_best['prediction_hash']}`），选模 IC=`{_best['ic_mean']:.4f}`
    print(
        f"{_case_study}: validation GBM {_best['config_name']} "
        f"({_best['prediction_hash']}), selection IC={_best['ic_mean']:.4f}"
    )


# %%
def load_predictions(case_study: str) -> pl.DataFrame:
    # 中文说明
    # 读取一份标准格式的验证预测面板，并拒绝不合规的键。
    """Load one canonical validation prediction panel and reject malformed keys."""
    cfg = BEST_GBM[case_study]
    path = (
        REGISTRY_ROOTS[case_study] / "predictions" / cfg["prediction_hash"] / "predictions.parquet"
    )
    df = pl.read_parquet(path)
    id_col = cfg["id_col"]
    required = ["timestamp", id_col, "fold", "prediction", "actual"]
    missing = set(required) - set(df.columns)
    if missing or df.select(required).null_count().sum_horizontal().item() > 0:
        raise ValueError(f"Malformed {case_study} prediction panel: missing={sorted(missing)}")
    if df.select(id_col, "timestamp", "fold").is_duplicated().any():
        raise ValueError(f"Duplicate canonical keys in {case_study} prediction panel")
    return df.select(required)


# %%
preds = {cs: load_predictions(cs) for cs in REGISTRY_ROOTS}
for cs, df in preds.items():
    cfg = BEST_GBM[cs]
    # 显示文字：`{cs}`：`{df.height:,}` 行，`{df[cfg['id_col']].n_unique()}` 个标的，`{df['fold'].n_unique()}` 个验证折，日期从 `{df['timestamp'].min():%Y-%m-%d}` 至 `{df['timestamp'].max():%Y-%m-%d}`
    print(
        f"{cs}: {df.height:,} rows, {df[cfg['id_col']].n_unique()} entities, "
        f"{df['fold'].n_unique()} validation folds, "
        # 使用 strftime 而非 .date()：有的预测产物时间戳是 Date，有的为 Datetime，etfs 中两种都有；`datetime.date` 本身没有 .date() 方法，两种类型则都可按同样方式格式化。
        f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}"
    )

# %% [markdown]
# <a id="3-signal-strength-of-the-underlying-gbm-predictions"></a>
#
# ## 3. 基础 GBM 预测的信号强度
#
# 基础信号确有横截面预测力时，保形仓位配置才可能增加价值。如果 IC 接近零，无论给*什么*信号按不确定性的倒数加权，都无法挽救策略，区间宽度只是在重新缩放噪声。
#
# 汇总逐日横截面 Spearman IC，并以至少 $h-1$ 阶滞后进行 Newey–West 推断。每日 IC 共享重叠的 5 日或 21 日前瞻收益，因此须考虑标签期限。这些描述性诊断仍在用于选择 GBM 的同一验证面板上计算，不能证明不存在选模偏差的样本外优势。

# %%
ic_summaries = {}
for cs, df in preds.items():
    id_col = BEST_GBM[cs]["id_col"]
    horizon = HORIZON_ETF if cs == "etfs" else HORIZON_CME
    sig_df = df.rename(
        {
            "prediction": "factor",
            "actual": f"{horizon}D_fwd_return",
        }
    ).select(["timestamp", id_col, "factor", f"{horizon}D_fwd_return"])
    _, ic_values = extract_signal_ic_series(
        sig_df,
        period=horizon,
        date_col="timestamp",
        asset_col=id_col,
    )
    hac = compute_ic_hac_stats(np.asarray(ic_values), label_horizon=horizon)
    ic_summaries[cs] = {
        "mean": hac["mean_ic"],
        "t_stat": hac["t_stat"],
        "p_value": hac["p_value"],
        "pct_positive": float(np.mean(np.asarray(ic_values) > 0)),
        "effective_lags": hac["effective_lags"],
        "horizon": horizon,
        "n_dates": len(ic_values),
    }

for cs, s in ic_summaries.items():
    # 显示文字：`{cs}`：平均 IC=`{s['mean']:+.4f}`，HAC t 统计量=`{s['t_stat']:+.2f}`（滞后=`{s['effective_lags']}`），`{s['n_dates']:,}` 个验证日中 `{s['pct_positive']:.1%}` 日为正
    print(
        f"{cs}: mean IC={s['mean']:+.4f}, HAC t={s['t_stat']:+.2f} "
        f"(lags={s['effective_lags']}), positive on {s['pct_positive']:.1%} "
        f"of {s['n_dates']:,} validation dates"
    )

# %% [markdown]
# 平均 IC 和正 IC 日期占比描述选定信号是否真的能排序收益。HAC 统计量防止因标签重叠而高估精度。结果仍是选模后的验证证据。下一节问另一个问题：不同标的的残差宽度是否差异足够大，让按宽度倒数配置与等权配置有实质区别？

# %% [markdown]
# <a id="4-per-entity-mondrian-widths-without-future-fold-calibration"></a>
#
# ## 4. 逐标的计算 Mondrian 宽度，避免用未来折校准
#
# 对每个折 $k$ 和标的 $i$，用严格早于该折的各折绝对残差计算保形顺序统计量。另剔除最后 $h$ 个时间戳，因为折 $k$ 开始时这些标签还不可观察。用于第 $k$ 折预测的宽度为
#
# $$\Delta_{i,k} = 2 \cdot r_{(\lceil(n+1)(1-\alpha)\rceil)},$$
#
# 其中 $r_{(j)}$ 是排序后的第 $j$ 个残差，秩的上限为 $n$。最早一折没有合格的历史校准池，因此直接排除，不借用未来残差。如此一来，所有纳入评估的折都遵循同一向前滚动约定。
#
# 逐标的校准带来横截面宽度差异，构成 $1/\Delta_i$ 加权的依据。若将标的合在一起做拆分式保形校准，每折只会得到一个宽度，保形加权就会退化成等权。


# %% [markdown]
# 有限样本的秩采用标准拆分式保形的 $(n+1)$ 修正。执行前也会用手算的基准答案检验这个小函数。


# %%
def conformal_order_stat(residuals: np.ndarray, alpha: float) -> float:
    # 中文说明
    # 返回有限样本拆分式保形残差的顺序统计量。
    """Return the finite-sample split-conformal residual order statistic."""
    ordered = np.sort(np.asarray(residuals, dtype=float))
    if ordered.size == 0:
        raise ValueError("Conformal calibration requires at least one residual")
    rank = min(int(np.ceil((ordered.size + 1) * (1.0 - alpha))), ordered.size)
    return float(ordered[rank - 1])


# %% [markdown]
# 各折顺序按时间戳而非数字编号确定。只有当残差的起始时间加上标签期限仍严格早于折 $k$ 的第一个时间戳时，才准许该残差进入折 $k$ 的校准池。


# %%
def mondrian_widths(df: pl.DataFrame, id_col: str, horizon: int, alpha: float) -> pl.DataFrame:
    # 中文说明
    # 对每个可评估折，按严格先于当前且留足标签隔离期的样本计算宽度。
    """Compute strictly prior, horizon-embargoed widths for each evaluable fold."""
    calendar = df.select("timestamp").unique().sort("timestamp").with_row_index("time_index")
    panel = df.join(calendar, on="timestamp").with_columns(
        abs_resid=(pl.col("actual") - pl.col("prediction")).abs()
    )
    fold_starts = (
        panel.group_by("fold").agg(start_index=pl.col("time_index").min()).sort("start_index")
    )

    rows: list[dict[str, str | int | float]] = []
    for fold, start_index in fold_starts.iter_rows():
        if start_index == fold_starts["start_index"].min():
            continue
        current_ids = panel.filter(pl.col("fold") == fold)[id_col].unique()
        calibration = panel.filter(
            (pl.col("time_index") + horizon < start_index)
            & pl.col(id_col).is_in(current_ids.to_list())
        )
        for entity_key, group in calibration.group_by(id_col):
            entity = entity_key[0]
            quantile = conformal_order_stat(group["abs_resid"].to_numpy(), alpha)
            if quantile <= 0:
                raise ValueError(f"Non-positive conformal width for {entity}, fold {fold}")
            rows.append(
                {
                    id_col: entity,
                    "fold": int(fold),
                    "width": 2.0 * quantile,
                    "n_calibration": group.height,
                }
            )
    return pl.DataFrame(rows)


# %%
widths = {}
for cs, df in preds.items():
    config = BEST_GBM[cs]
    horizon = HORIZON_ETF if cs == "etfs" else HORIZON_CME
    widths[cs] = mondrian_widths(df, config["id_col"], horizon, CONFORMAL_ALPHA)

for cs, w in widths.items():
    # 显示文字：`{cs}`：`{w['fold'].n_unique()}` 个可评估折中共有 `{w.height}` 个标的–折宽度；中位数=`{w['width'].median():.4f}`，范围 `{w['width'].min():.4f}` 至 `{w['width'].max():.4f}`
    print(
        f"{cs}: {w.height} entity-fold widths across {w['fold'].n_unique()} evaluable folds; "
        f"median={w['width'].median():.4f}, range={w['width'].min():.4f} to "
        f"{w['width'].max():.4f}"
    )

# %% [markdown]
# 两种标签的预测期限不同，不能直接比较原始宽度。将每个宽度除以本案例的宽度中位数，可以单独衡量相对横截面离散程度；正是这个量决定宽度倒数配置偏离等权多少。


# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for (cs, w), color in zip(widths.items(), ml4t_palette(2, categorical=True), strict=True):
    relative_width = np.sort(w["width"].to_numpy() / w["width"].median())
    cumulative_share = np.arange(1, relative_width.size + 1) / relative_width.size
    ax.step(relative_width, cumulative_share, where="post", label=cs, color=color)

ax.axvline(1.0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
ax.set_xscale("log")
# 显示文字：保形区间宽度／本案例中位数（对数刻度）
ax.set_xlabel("Conformal width / case-study median (log scale)")
# 显示文字：标的–折宽度的累积占比
ax.set_ylabel("Cumulative share of entity-fold widths")
# 显示文字：验证面板
ax.legend(title="Validation panel")
# 显示文字：相对各自面板中位数的保形区间宽度
# 显示文字：有限样本 Mondrian 宽度；仅用严格较早且已留出标签隔离期的数据校准
add_message_title(
    ax,
    "Conformal widths relative to each panel's own median",
    subtitle="Finite-sample Mondrian widths; strictly prior, horizon-embargoed calibration",
)
# 显示文字：两条阶梯曲线显示标的–折宽度的累积占比。横轴按对数刻度表示宽度除以本案例中位数，虚线标出中位数。CME 曲线较平缓。
show_with_alt(
    fig,
    "Two step curves of the cumulative share of entity-fold conformal widths against width divided by the case study's own median, on a logarithmic horizontal axis, with a dashed line at the median. The CME curve is the flatter of the two.",
)

# %% [markdown]
# <a id="5-allocation-rules"></a>
#
# ## 5. 配置规则
#
# 在每个时间戳 $t$，先按有正负号的 $\hat y_{i,t}$ 取前 $K$ 个标的，只在预测为正的行中选择（根据收益得分构建纯多头组合）；再分别按三条规则形成权重：
#
# - **等权**：$w_i = 1/K$。
# - **保形区间加权**：$w_i = (1/\Delta_{i,t}) / \sum_{j \in \text{top-}K}(1/\Delta_{j,t})$。
# - **得分加权**：$w_i = \hat y_{i,t} / \sum_{j \in \text{top-}K}\hat y_{j,t}$。
#
# 所有权重非负且和为一，保证组合只做多。在 $t$ 时，对应的已实现组合收益为 $r_t = \sum_i w_{i,t}\,y_{i,t}$，其中 $y_{i,t}$ 为与预测时间戳对齐的前瞻收益标签（Parquet 中的 `actual` 列）。若在 $t$ 预测收益为正的标的少于 $K$ 个，就以实际数量组建组合；如果没有正值则跳过该时间戳。


# %% [markdown]
# 剔除无法校准的第一折后，对其余数据只生成一份全局调仓日历。日历不在折边界重置，因而相邻折不会重新引入重叠的前瞻收益窗口。


# %%
def nonoverlap_schedule(df: pl.DataFrame, horizon: int) -> pl.DataFrame:
    # 中文说明
    # 在整个评估面板上按标签期限等距选日期，统一确定调仓时间戳。
    """Select every horizon-th timestamp once across the full evaluation panel."""
    return (
        df.select("timestamp")
        .unique()
        .sort("timestamp")
        .with_row_index("time_index")
        .filter(pl.col("time_index") % horizon == 0)
        .select("timestamp")
    )


# %% [markdown]
# 三种配置方法共用得分为正的前 $K$ 名标的。只有入选标的内部的权重不同，从而隔离仓位配置决策的影响。


# %%
def build_portfolio_returns(
    df: pl.DataFrame,
    widths: pl.DataFrame,
    id_col: str,
    top_k: int,
    horizon: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 生成不重叠的验证期收益及保留原始标的标识的权重。
    """Build non-overlapping validation returns and native-identifier weights."""
    panel = df.join(
        widths.select(id_col, "fold", "width"), on=[id_col, "fold"], how="inner"
    ).drop_nulls(subset=["prediction", "actual", "width"])
    panel = panel.join(nonoverlap_schedule(panel, horizon), on="timestamp", how="inner")
    panel = panel.filter(pl.col("prediction") > 0).with_columns(
        rank=pl.col("prediction").rank(method="ordinal", descending=True).over("timestamp")
    )
    top = panel.filter(pl.col("rank") <= top_k)

    inv_w = 1.0 / pl.col("width")
    score = pl.col("prediction")

    top = top.with_columns(
        w_ew=pl.lit(1.0) / pl.len().over("timestamp"),
        w_conf=inv_w / inv_w.sum().over("timestamp"),
        w_score=score / score.sum().over("timestamp"),
    )

    realized = (
        top.group_by("timestamp")
        .agg(
            ret_ew=(pl.col("w_ew") * pl.col("actual")).sum(),
            ret_conf=(pl.col("w_conf") * pl.col("actual")).sum(),
            ret_score=(pl.col("w_score") * pl.col("actual")).sum(),
        )
        .sort("timestamp")
    )
    weights_long = top.select("timestamp", id_col, "w_ew", "w_conf", "w_score").sort(
        "timestamp", id_col
    )
    return realized, weights_long


# %% [markdown]
# 单边换手率是权重 $L_1$ 变化的一半。除以二可避免将一次卖出和与之对应的买入记成两次资金重新配置。


# %%
def compute_turnover(weights_long: pl.DataFrame, id_col: str, weight_col: str) -> float:
    # 中文说明
    # 返回相邻调仓期之间单边换手率的均值。
    """Return mean one-way turnover across consecutive rebalances."""
    w = weights_long.pivot(
        index="timestamp", on=id_col, values=weight_col, aggregate_function="first"
    ).fill_null(0.0)
    arr = w.drop("timestamp").to_numpy()
    if arr.shape[0] < 2:
        return float("nan")
    return float(0.5 * np.mean(np.abs(np.diff(arr, axis=0)).sum(axis=1)))


# %% [markdown]
# 四项统计量直接来自 `ml4t.diagnostic`，未在这里重写；传入各函数的年化期数是每年不重叠的持有期个数，而非日频的 252。因为收益序列在每次调仓时才有一条观测，误按日频年化会夸大各比率。`annual_return` 根据实际收益路径做复利，而非使用收益算术均值，因此与在同一路径上计算的回撤一致。


# %%
def metric_block(
    rets: pl.DataFrame, weights: pl.DataFrame, id_col: str, horizon: int
) -> dict[str, dict[str, float]]:
    # 中文说明
    # 计算三种配置方法与实际净值路径一致的验证指标。
    """Compute path-consistent validation metrics for the three allocators."""
    periods_per_year = TRADING_DAYS_PER_YEAR / horizon

    out: dict[str, dict[str, float]] = {}
    for name, ret_col, w_col in [
        ("baseline_equal_weight", "ret_ew", "w_ew"),
        ("conformal_weighted", "ret_conf", "w_conf"),
        ("score_weighted", "ret_score", "w_score"),
    ]:
        r = rets[ret_col].to_numpy()
        out[name] = {
            "sharpe": sharpe_ratio(r, periods_per_year=periods_per_year),
            "sortino": sortino_ratio(r, periods_per_year=periods_per_year),
            "max_drawdown": float(max_drawdown(r)),
            "win_rate": float((r > 0).mean()),
            "avg_turnover": compute_turnover(weights, id_col, w_col),
            "n_obs": int(r.shape[0]),
            "ann_return": annual_return(r, periods_per_year=periods_per_year),
        }
    return out


# %% [markdown]
# **关于再平衡与年化。** 尽管预测面板为日频，每行的 `actual` 却是 5 日或 21 日前瞻收益。为免重叠抬高夏普比率、扰乱回撤核算，全局日历每隔 `HORIZON` 个交易日取一个日期，在折边界不重新开始。夏普比率按 $\sqrt{252/h}$ 年化：对 $h=21$ 的 ETF，年化因子为 $\sqrt{252/21}$；对 $h=5$ 的 CME，则是 $\sqrt{252/5}$。在调仓日 $t$，组合已实现收益为 $\sum_i w_{i,t}\,y_{i,t}$，其中 $y_{i,t}$ 为 $h$ 日前瞻收益，入选组合持有至该期结束，中途不调仓。

# %% [markdown]
# 两个案例均用相同的表结构，便于以同样的方式阅读。


# %%
def allocator_table(metrics: dict[str, dict[str, float]]) -> pl.DataFrame:
    # 中文说明
    # 每个仓位规则占一行，列出第 8 节绘制的四项指标。
    """One row per sizing rule, carrying the four measures section 8 draws."""
    labels = {
        "baseline_equal_weight": "Equal weight",
        "conformal_weighted": "Conformal weighted",
        "score_weighted": "Score weighted",
    }
    return pl.DataFrame(
        [
            {
                "sizing rule": label,
                "annualized Sharpe": metrics[key]["sharpe"],
                "annualized return": metrics[key]["ann_return"],
                "maximum drawdown": metrics[key]["max_drawdown"],
                "mean one-way turnover": metrics[key]["avg_turnover"],
            }
            for key, label in labels.items()
        ]
    )


# %% [markdown]
# <a id="6-etfs-fwd_ret_21d"></a>
#
# ## 6. ETF（`fwd_ret_21d`）
#
# 第一折没有严格位于其前的校准残差，因而排除。其余各折共用一份每隔 21 个交易日调仓的全局日历。指标比较的是选定 GBM 的验证面板上各配置方法的表现，并非最终留出测试表现。

# %%
etf_rets, etf_weights = build_portfolio_returns(
    preds["etfs"], widths["etfs"], "symbol", TOP_K_ETF, HORIZON_ETF
)
etf_metrics = metric_block(etf_rets, etf_weights, "symbol", HORIZON_ETF)
# 显示文字：ETF：`{etf_rets.height}` 次互不重叠的验证期调仓
print(f"ETFs: {etf_rets.height} non-overlapping validation rebalances")

# %%
allocator_table(etf_metrics)

# %% [markdown]
# <a id="7-cme-futures-fwd_ret_5d"></a>
#
# ## 7. CME 期货（`fwd_ret_5d`）
#
# 同样剔除第一折，其余各折采用统一的五交易日调仓安排。实体标识值是 CME 品种根代码，预测文件与其他案例一样将其存在 `symbol` 下。

# %%
cme_rets, cme_weights = build_portfolio_returns(
    preds["cme_futures"], widths["cme_futures"], "symbol", TOP_K_CME, HORIZON_CME
)
cme_metrics = metric_block(cme_rets, cme_weights, "symbol", HORIZON_CME)
# 显示文字：CME 期货：`{cme_rets.height}` 次互不重叠的验证期调仓
print(f"CME futures: {cme_rets.height} non-overlapping validation rebalances")

# %%
allocator_table(cme_metrics)

# %% [markdown]
# <a id="8-allocation-trade-offs-on-validation"></a>
#
# ## 8. 验证期内各配置规则的取舍
#
# 各图使用相同的案例横轴及配置方法颜色。夏普比率和年化收益衡量回报，最大回撤衡量路径风险，单边换手率则显示各仓位规则改变头寸的力度。

# %%
case_metrics = {"ETFs": etf_metrics, "CME futures": cme_metrics}
method_keys = ["baseline_equal_weight", "conformal_weighted", "score_weighted"]
method_labels = ["Equal weight", "Conformal", "Score"]
metric_specs = [
    ("sharpe", "Annualized Sharpe"),
    ("ann_return", "Annualized return"),
    ("max_drawdown", "Maximum drawdown"),
    ("avg_turnover", "Mean one-way turnover"),
]

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])
x = np.arange(len(case_metrics))
bar_width = 0.24
colors = ml4t_palette(3, categorical=True)
legend_handles = []
for panel_index, (ax, (metric, label)) in enumerate(zip(axes.flat, metric_specs, strict=True)):
    for offset, (method, method_label, color) in enumerate(
        zip(method_keys, method_labels, colors, strict=True)
    ):
        values = [metrics[method][metric] for metrics in case_metrics.values()]
        bars = ax.bar(
            x + (offset - 1) * bar_width, values, bar_width, label=method_label, color=color
        )
        if panel_index == 0:
            legend_handles.append(bars)
    zero_line(ax)
    ax.set_xticks(x, case_metrics.keys())
    ax.set_ylabel(label)
    if metric in {"ann_return", "max_drawdown"}:
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")

# 显示文字：两个案例面板、同样三种仓位规则的四项指标
fig.suptitle("Four measures of the same three sizing rules, on two panels")
fig.legend(legend_handles, method_labels, loc="outside lower center", ncol=3)
# 显示文字：四幅图分别比较 ETF 与 CME 面板上的等权、保形加权和得分加权：年化夏普比率、年化收益率、最大回撤与平均单边换手率。每幅图中每个案例各三根柱。
show_with_alt(
    fig,
    "Four panels comparing equal-weight, conformal and score-weighted sizing on the ETF and CME panels: annualized Sharpe, annualized return, maximum drawdown and mean one-way turnover, three grouped bars per case study in each panel.",
)

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 两个面板、三种仓位规则，每种各有四项指标。第 6、7 节已经制表，这里在四幅图中集中展示。每次调仓三条规则都选择相同标的，结果差别仅由权重造成。
#
# 阅读夏普比率图时应结合换手率图。如果某规则夏普比率提高，却也带来更多换手，目前还不能证明值得使用，因为比较用的是扣除换手成本前的毛收益。第 18 章才估算会被成本吃掉多少。两案例的底层信号强度也不同，第 3 节以平均 IC 的 HAC t 统计量报告了这一点。若信号不能为收益排序，调整仓位只是在重新缩放噪声，最后的夏普比率多高也改变不了这一事实。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **逐标的校准产生仓位信号。** 若将所有标的合并校准，每折只会得到一个宽度，按宽度倒数配置就会退化为等权。有限样本 Mondrian 宽度仅使用在下一折开始前已能观测到标签的历史残差。第一折没有可用的校准残差，因此将其剔除，不用未来残差补足。
#
# 2. **按宽度倒数配置，依赖于残差离散程度的稳定性。** 这种规则将更多资金分配给模型历史残差较窄的标的。只有当标的在校准窗口中的残差较窄、且在评估窗口中仍然较窄时，这样配置才有帮助。保形预测并不保证这一点，本例是否如此，要看输出的比较结果。
#
# 3. **宽度有差异是必要条件，但并不充分。** 按宽度倒数计算的权重偏离等权的幅度取决于标的间宽度的相对差异。因此，如果面板中各标的的宽度十分接近，得到的组合也会接近等权组合。宽度差异使规则能够调整仓位，却不能保证这种调整带来收益。不确定性可以改变仓位大小，无法凭空产生方向性预测信号。
#
# 4. **将这些结果作为验证诊断。** GBM 是按同一登记面板上的验证 IC 选出的。只有在任何选择步骤都未使用过的留出集上评估，配置方法的排名才能算作样本外证据。
#
# **下一篇**：[`08_library_comparison`](08_library_comparison.ipynb) 将四个资产配置库用于同一问题，并比较各自的结果。
#
# **书中对应内容**：第 17.4 节将保形区间加权配置与波动率倒数加权、得分加权和等权基准并列介绍。
