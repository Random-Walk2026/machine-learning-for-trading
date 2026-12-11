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
# <a id="from-signals-to-returns-the-reality-check"></a>
#
# # 从信号到收益：用回测检验现实表现
#
# **Docker 镜像**：`ml4t`
#
# **目的**：在 ETF 面板上完成一项端到端教学回测，将机器学习生成的信号
# 与动量和等权基准比较，观察排序信号在承担换手与交易成本后还剩下多少收益。
#
# **学习目标**
#
# - 按案例统一规定的 8 折向前滚动交叉验证训练岭回归和逻辑回归模型
# - 将信号转换为只做多排名前 10 只资产的等权组合
# - 计算成本前、成本后夏普比率，以及年化收益率、波动率、回撤和换手率
# - 将单边成本定为 `COST_BPS`，量化交易成本拖累如何拉开高换手机器学习策略与低换手基准的表现
#
# **书中对应内容**：第 11.6 节“案例研究的启示”
# （本章综合讨论信息系数 IC 与净夏普比率的段落）。
#
# **预备知识**
#
# - 第 7 章生成的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章生成的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - 通过 `data.load_etfs()` 载入 ETF 价格
# - 使用 `setup.yaml` 的评估部分规定的向前滚动切分
#
# **说明**：本回测为教学有意作了简化。
# 包含成交建模、滑点和风险管理的生产级回测见*第 16 章*。带换手约束的组合构建见*第 17 章*，交易成本建模见*第 18 章*。

# %% tags=[]
# 中文说明
# 从信号到收益：以教学回测检验排序信号扣除成本后的实际表现。
"""From Signals to Returns: The Reality Check - a pedagogical backtest of ranking signals net of cost."""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
TOP_N = 10
COST_BPS = 10
MAX_SYMBOLS = 0
MAX_FOLDS = 0

# %% tags=[]
set_global_seeds(SEED)

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")

TRADING_DAYS_PER_YEAR = 252

# %% [markdown] tags=[]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 从第 8 章读取特征、第 7 章读取标签，通过统一加载器读取 ETF 价格，并按 `setup.yaml` 的评估部分读取约定的向前滚动交叉验证切分。

# %% tags=[]
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
labels = pl.read_parquet(CASE_DIR / "labels" / "fwd_ret_21d.parquet")

prices = (
    load_etfs()
    .sort("symbol", "timestamp")
    .with_columns(daily_ret=pl.col("close").pct_change().over("symbol"))
)

# 显示文字：特征：`{features.shape[0]:,}` 行，`{features['symbol'].n_unique()}` 只资产
print(f"Features: {features.shape[0]:,} rows, {features['symbol'].n_unique()} assets")
# 显示文字：标签：`{labels.shape[0]:,}` 行
print(f"Labels:   {labels.shape[0]:,} rows")

# %% tags=[]
# 连接特征与标签
data = features.join(labels, on=["timestamp", "symbol"], how="inner").drop_nulls(
    subset=["fwd_ret_21d"]
)

if MAX_SYMBOLS > 0:
    keep_assets = data["symbol"].unique().sort().head(MAX_SYMBOLS).to_list()
    data = data.filter(pl.col("symbol").is_in(keep_assets))
    prices = prices.filter(pl.col("symbol").is_in(keep_assets))

EXCLUDE = {"timestamp", "symbol", "regime", "fwd_ret_21d"}
feature_cols = [c for c in data.columns if c not in EXCLUDE and data[c].dtype.is_numeric()]
# 显示文字：合并后：`{data.shape[0]:,}` 行，`{len(feature_cols)}` 个特征
print(f"Combined: {data.shape[0]:,} rows, {len(feature_cols)} features")

# %% tags=[]
# 从 setup.yaml 的评估部分生成向前滚动交叉验证切分
splits = generate_cv_splits(data, case_study_id="etfs", label_buffer="21D")
if MAX_FOLDS > 0:
    splits = splits[:MAX_FOLDS]
# 显示文字：交叉验证折数：`{len(splits)}`
print(f"CV folds: {len(splits)}")

# %% [markdown] tags=[]
# <a id="walk-forward-prediction"></a>
#
# ## 向前滚动预测
#
# 切分方案来自该案例 `setup.yaml` 中的 `evaluation` 部分，规定使用八折，每折训练十年、验证一年，按年向前推进。`label_buffer="21D"` 会剔除 21 日前瞻标签所需的 21 个交易日，以免任何训练行的标签在本折验证窗口内才确定。上一个单元格打印了本次实际使用的折数。
#
# 每一折只训练一次岭回归和逻辑回归，再对整个验证窗口预测。动量方法直接根据 `ret_126d` 排名，无需训练。


# %% tags=[]
def rank_top_n(assets, scores, top_n):
    # 中文说明
    # 按得分选取排名前 N 的标的，返回等权权重字典。
    """Select top-N symbols by score, return equal-weight dict."""
    valid = ~np.isnan(scores)
    effective_n = min(top_n, int(valid.sum()))
    if effective_n == 0:
        return {}
    order = np.argsort(-np.where(valid, scores, -np.inf))
    selected = [assets[i] for i in order[:effective_n]]
    w = 1.0 / effective_n
    return {s: w for s in selected}


# %% [markdown] tags=[]
# 岭回归和逻辑回归在每一折的训练窗口各拟合一次，正则化强度均用库的默认值。如何严谨地选择这些强度见 `04_nested_cv_hpo`；本篇考察的是把信号用于实际交易后会发生什么。

# %% tags=[]
fold_models = []

for fold in splits:
    fold_num = fold["fold"]
    train_start = date.fromisoformat(str(fold["train_start"])[:10])
    train_end = date.fromisoformat(str(fold["train_end"])[:10])
    val_start = date.fromisoformat(str(fold["val_start"])[:10])
    val_end = date.fromisoformat(str(fold["val_end"])[:10])

    train = data.filter((pl.col("timestamp") >= train_start) & (pl.col("timestamp") <= train_end))
    val = data.filter((pl.col("timestamp") >= val_start) & (pl.col("timestamp") <= val_end))

    if len(train) == 0 or len(val) == 0:
        # 显示文字：第 `{fold_num}` 折：跳过（无数据）
        print(f"  Fold {fold_num}: skipped (no data)")
        continue

    X_train = np.nan_to_num(train.select(feature_cols).to_numpy(), nan=0.0)
    y_train = train["fwd_ret_21d"].to_numpy()

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_train)

    y_dir = (y_train > 0).astype(int)
    logit = LogisticRegression(C=1.0, max_iter=200, solver="lbfgs")
    logit.fit(X_train_s, y_dir)

    fold_models.append((fold_num, scaler, ridge, logit, val, len(train)))

train_summary = pl.DataFrame(
    {"Fold": [fm[0] for fm in fold_models], "Train rows": [fm[5] for fm in fold_models]}
)
train_summary

# %% [markdown] tags=[]
# <a id="signal-to-portfolio-conversion"></a>
#
# ### 从信号构造投资组合
#
# 在验证窗口内的每个月末调仓日，根据各自信号对标的排序，取前 N 只组成等权多头组合。动量法不使用模型，直接按 `ret_126d` 排名。

# %% tags=[]
all_predictions = []
all_weights = []

for fold_num, scaler, ridge, logit, val, _ in fold_models:
    val_dates = val.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
    reb_dates = []
    for i, d in enumerate(val_dates):
        if i + 1 < len(val_dates):
            if val_dates[i + 1].month != d.month:
                reb_dates.append(d)
    if val_dates:
        reb_dates.append(val_dates[-1])

    for reb_date in reb_dates:
        cs = val.filter(pl.col("timestamp") == reb_date)
        if len(cs) < TOP_N:
            continue

        assets = cs["symbol"].to_list()
        n_assets = len(assets)
        y_actual = cs["fwd_ret_21d"].to_numpy()
        mom_scores = cs["ret_126d"].to_numpy()

        X_val = np.nan_to_num(cs.select(feature_cols).to_numpy(), nan=0.0)
        X_val_s = scaler.transform(X_val)
        ridge_preds = ridge.predict(X_val_s)
        logit_probs = logit.predict_proba(X_val_s)[:, 1]

        all_weights.append((reb_date, "equal", {a: 1.0 / n_assets for a in assets}))
        all_weights.append((reb_date, "momentum", rank_top_n(assets, mom_scores, TOP_N)))
        all_weights.append((reb_date, "ridge", rank_top_n(assets, ridge_preds, TOP_N)))
        all_weights.append((reb_date, "logistic", rank_top_n(assets, logit_probs, TOP_N)))
        all_predictions.append((reb_date, assets, y_actual, mom_scores, ridge_preds, logit_probs))

# 显示文字：合计：`{len(fold_models)}` 折共生成 `{len(all_weights)}` 份权重快照
print(f"Total: {len(all_weights)} weight snapshots across {len(fold_models)} folds")

# %% [markdown] tags=[]
# <a id="compute-portfolio-returns"></a>
#
# ## 计算组合收益
#
# 将权重向前填充至日频，按 $r_{p,t} = \sum_i w_{i,t} \cdot r_{i,t}$ 计算组合日收益。换手率在每个调仓日衡量。

# %% tags=[]
strategies = ["equal", "momentum", "ridge", "logistic"]

# 日收益矩阵（日期 × 资产）
daily_rets = (
    prices.select(["timestamp", "symbol", "daily_ret"])
    .pivot(on="symbol", index="timestamp", values="daily_ret")
    .sort("timestamp")
)

all_assets = [c for c in daily_rets.columns if c != "timestamp"]
dates_array = daily_rets["timestamp"].to_list()
ret_matrix = daily_rets.select(all_assets).to_numpy()
sym_to_idx = {s: i for i, s in enumerate(all_assets)}

# %% tags=[]
# 取得验证期的起止边界
first_val = min(date.fromisoformat(str(s["val_start"])[:10]) for s in splits)
last_val = max(date.fromisoformat(str(s["val_end"])[:10]) for s in splits)

results = {}

for strat in strategies:
    strat_weights = [(d, w) for d, s, w in all_weights if s == strat]
    if not strat_weights:
        continue
    # 交叉验证切分按从新到旧的顺序给出，而模拟按日期向前推进，因此这里先将快照按时间升序排序。若沿用原顺序，只有最新一折的权重会实际生效。
    strat_weights.sort(key=lambda dw: dw[0])

    T = len(dates_array)
    N = len(all_assets)
    port_ret = np.full(T, np.nan)
    turnover_series = np.zeros(T)

    weight_snapshots = []
    for d, w_dict in strat_weights:
        w_arr = np.zeros(N)
        for sym, wt in w_dict.items():
            if sym in sym_to_idx:
                w_arr[sym_to_idx[sym]] = wt
        weight_snapshots.append((d, w_arr))

    current_w = np.zeros(N)
    snap_idx = 0

    for t, d in enumerate(dates_array):
        # 先使用收盘前已持有的权重计算当日收益，再调仓。信号到收盘才可知，由它决定的头寸从下一根价格柱开始获得收益。
        day_rets_row = ret_matrix[t]
        valid = ~np.isnan(day_rets_row)
        if current_w.sum() > 0 and valid.any():
            safe_rets = np.where(valid, day_rets_row, 0.0)
            port_ret[t] = np.dot(current_w, safe_rets)

        if snap_idx < len(weight_snapshots) and d >= weight_snapshots[snap_idx][0]:
            new_w = weight_snapshots[snap_idx][1]
            turnover_series[t] = np.sum(np.abs(new_w - current_w)) / 2.0
            current_w = new_w.copy()
            snap_idx += 1

    results[strat] = {"daily_ret": port_ret, "turnover": turnover_series}

# %% [markdown] tags=[]
# <a id="performance-summary"></a>
#
# ## 绩效汇总
#
# 在各折覆盖的验证期内，计算成本前和成本后的年化夏普比率，以及年化收益率、波动率、最大回撤和年均换手率。


# %% tags=[]
def max_drawdown(cum_returns):
    # 中文说明
    # 根据累计收益序列计算最大回撤。
    """Maximum drawdown from cumulative return series."""
    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    return float(np.nanmin(dd))


# %% tags=[]
# 对各策略计算测试期内的年化指标
mask = np.array([first_val <= d <= last_val for d in dates_array])
dates_bt = [d for d, m in zip(dates_array, mask, strict=False) if m]

summary_rows = []
for strat in strategies:
    r = results[strat]["daily_ret"]
    to = results[strat]["turnover"]

    r_bt = r[mask]
    to_bt = to[mask]
    valid = ~np.isnan(r_bt)
    r_clean = r_bt[valid]

    if len(r_clean) == 0:
        continue

    ann_ret = float(np.mean(r_clean) * TRADING_DAYS_PER_YEAR)
    ann_vol = float(np.std(r_clean, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe_gross = ann_ret / ann_vol if ann_vol > 0 else 0.0

    # 换手率是单边口径；乘以 2，才能向买入和卖出两条腿各收取 COST_BPS，相当于单边 `COST_BPS` 个基点。
    cost_per_day = to_bt * 2 * COST_BPS / 10_000
    r_net = r_bt - cost_per_day
    r_net_clean = r_net[valid]
    ann_ret_net = float(np.mean(r_net_clean) * TRADING_DAYS_PER_YEAR)
    sharpe_net = ann_ret_net / ann_vol if ann_vol > 0 else 0.0

    cum = np.cumprod(1 + r_clean)
    mdd = max_drawdown(cum)

    n_years = len(r_clean) / TRADING_DAYS_PER_YEAR
    ann_turnover = float(to_bt.sum() / n_years) if n_years > 0 else 0.0

    summary_rows.append(
        {
            "strategy": strat,
            "sharpe_gross": round(sharpe_gross, 2),
            "sharpe_net": round(sharpe_net, 2),
            "ann_return_pct": round(ann_ret * 100, 1),
            "ann_vol_pct": round(ann_vol * 100, 1),
            "max_dd_pct": round(mdd * 100, 1),
            "ann_turnover_pct": round(ann_turnover * 100, 0),
        }
    )

summary = pl.DataFrame(summary_rows)
summary

# %% [markdown] tags=[]
# <a id="equity-curves-and-turnover"></a>
#
# ## 净值曲线与换手率
#
# 两幅图覆盖验证期：上图为初始 \$1 的净值增长，同色实线表示策略的毛收益，虚线表示扣除成本的净收益；下图为每次月度调仓的单边换手率。

# %% tags=[]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[3, 1], sharex=True)

colors = {
    "equal": COLORS["neutral"],
    "momentum": COLORS["blue"],
    "ridge": COLORS["amber"],
    "logistic": COLORS["copper"],
}
labels_map = {
    "equal": "Equal-Weight (1/N)",
    "momentum": "Momentum (ret_126d)",
    "ridge": "Ridge Regression",
    "logistic": "Logistic Regression",
}

for strat in strategies:
    r = results[strat]["daily_ret"][mask]
    to = results[strat]["turnover"][mask]
    valid = ~np.isnan(r)
    # 毛收益（实线）
    cum = np.cumprod(1 + np.where(valid, r, 0.0))
    lw = 1.0 if strat == "equal" else 1.5
    alpha = 0.5 if strat == "equal" else 1.0
    ax1.plot(dates_bt, cum, label=labels_map[strat], color=colors[strat], linewidth=lw, alpha=alpha)
    # 扣除成本的净收益（虚线，略去等权策略）
    if strat != "equal":
        cost_daily = to * 2 * COST_BPS / 10_000
        r_net = np.where(valid, r - cost_daily, 0.0)
        cum_net = np.cumprod(1 + r_net)
        ax1.plot(dates_bt, cum_net, color=colors[strat], linewidth=1.0, alpha=0.5, linestyle="--")

# 显示文字：初始 \$1 的净值增长
ax1.set_ylabel(r"Growth of \$1")
ax1.legend(loc="upper left", frameon=False, fontsize=8)
# 显示文字：各策略初始 \$1 的净值增长，`{first_val:%Y}` 至 `{last_val:%Y}`
ax1.set_title(rf"Growth of \$1 by strategy, {first_val:%Y} to {last_val:%Y}")

# 月度换手率柱形图
for strat in ["momentum", "ridge", "logistic"]:
    to = results[strat]["turnover"][mask]
    reb_mask = to > 0
    reb_dates_plot = [d for d, m in zip(dates_bt, reb_mask, strict=False) if m]
    reb_to_plot = to[reb_mask] * 100
    ax2.bar(
        reb_dates_plot,
        reb_to_plot,
        width=15,
        alpha=0.5,
        label=labels_map[strat],
        color=colors[strat],
    )

# 显示文字：换手率（%）
ax2.set_ylabel("Turnover (%)")
# 显示文字：日期
ax2.set_xlabel("Date")
ax2.legend(loc="upper right", frameon=False, fontsize=8)

# 显示文字：两幅图共用日期轴。上图显示一美元的累计增长，每个策略用一条实线表示毛收益，三个主动策略另用同色虚线表示净收益。等权组合只画毛收益。下图用柱形显示这三个主动策略每次月度调仓的单边换手率。
show_with_alt(
    fig,
    "Two panels on a shared date axis. Top: cumulative growth of one dollar, one solid line "
    "per strategy for gross returns, and for the three active strategies a dashed line of "
    "the same colour for that strategy net of cost. Equal weight is drawn gross only. "
    "Bottom: one-sided turnover as bars at each monthly rebalance, for those three.",
)

# %% [markdown] tags=[]
# <a id="ic-comparison"></a>
#
# ## 比较信息系数（IC）
#
# 在每个调仓日计算横截面 IC，再用最近十二次调仓的滚动窗口平滑。IC 衡量排名质量；上面的净值曲线显示为持有这一排名对应的组合，实际付出了多少代价。

# %% tags=[]
# 每行对应一个调仓日和一只资产，每个信号各有一列预测值。
panel_rows = []
for reb_date, assets, y_actual, mom_scores, ridge_preds, logit_probs in all_predictions:
    for j, sym in enumerate(assets):
        panel_rows.append(
            {
                "timestamp": reb_date,
                "symbol": sym,
                "fwd_ret": float(y_actual[j]),
                "momentum": float(mom_scores[j]),
                "ridge": float(ridge_preds[j]),
                "logistic": float(logit_probs[j]),
            }
        )

panel_df = pl.DataFrame(panel_rows)
ret_df = panel_df.select(["timestamp", "symbol", "fwd_ret"]).rename({"fwd_ret": "forward_return"})


def _ic_series(signal_col: str) -> pl.DataFrame:
    pred_df = panel_df.select(["timestamp", "symbol", signal_col]).rename(
        {signal_col: "prediction"}
    )
    return cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=5,
    ).select(["timestamp", pl.col("ic").alias(signal_col)])


ic_df = (
    _ic_series("momentum")
    .join(_ic_series("ridge"), on="timestamp", how="full", coalesce=True)
    .join(_ic_series("logistic"), on="timestamp", how="full", coalesce=True)
    .sort("timestamp")
)

for col in ["momentum", "ridge", "logistic"]:
    ic_df = ic_df.with_columns(pl.col(col).rolling_mean(12).alias(f"{col}_12m"))

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 4))

for col, color, label in [
    ("momentum_12m", COLORS["blue"], "Momentum"),
    ("ridge_12m", COLORS["amber"], "Ridge"),
    ("logistic_12m", COLORS["copper"], "Logistic"),
]:
    vals = ic_df[col].to_numpy()
    dates_ic = ic_df["timestamp"].to_list()
    ax.plot(dates_ic, vals, label=label, color=color)

ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
# 显示文字：滚动 12 个月 IC（Spearman）
ax.set_ylabel("Rolling 12-Month IC (Spearman)")
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：各信号的滚动 12 个月横截面 IC
ax.set_title("Rolling 12-month cross-sectional IC by signal")
ax.legend(frameon=False)
# 显示文字：按调仓日期绘制动量、岭回归和逻辑回归信号的滚动 12 个月横截面 Spearman IC，零处的虚线作参照。
show_with_alt(
    fig,
    "Rolling 12-month cross-sectional Spearman IC for momentum, Ridge and Logistic against "
    "the rebalance date, against a dashed line at zero.",
)

# 只有当日有足够数量的标的能取得价格、可以计算秩相关时，信号才有 IC 得分。精简运行可能导致某一信号在所有日期的 IC 都无定义，此时应明确报告无结果。
_mean_ic = {col: ic_df[col].drop_nulls().mean() for col in ["momentum", "ridge", "logistic"]}
_scored = {name: float(value) for name, value in _mean_ic.items() if value is not None}
_unscored = [name for name, value in _mean_ic.items() if value is None]

# %% tags=["results"]
_metrics = {row["strategy"]: row for row in summary.iter_rows(named=True)}
_best_net = max(_metrics, key=lambda name: _metrics[name]["sharpe_net"])
_by_turnover = sorted(_metrics, key=lambda name: _metrics[name]["ann_turnover_pct"])
_drag = {name: _metrics[name]["sharpe_gross"] - _metrics[name]["sharpe_net"] for name in _metrics}
_lines = [
    (
        "- Mean cross-sectional IC: "
        + ", ".join(f"{name} {value:+.3f}" for name, value in _scored.items())
        + (f" (undefined for {', '.join(_unscored)})" if _unscored else "")
        if _scored
        else "- No signal has a defined cross-sectional IC in this run: no rebalance date "
        "carried enough symbols to rank."
    ),
    f"- Highest net Sharpe: **{_best_net}** at {_metrics[_best_net]['sharpe_net']:.2f}, "
    f"turning over {_metrics[_best_net]['ann_turnover_pct']:.0f}% a year.",
    "- Annual turnover, ascending: "
    + ", ".join(f"{name} {_metrics[name]['ann_turnover_pct']:.0f}%" for name in _by_turnover),
    f"- Sharpe given up to cost at {COST_BPS} bps per side, in the same order: "
    + ", ".join(f"{name} {_drag[name]:.2f}" for name in _by_turnover),
]
if _scored:
    _lines.insert(
        1,
        f"- Highest mean cross-sectional IC: **{max(_scored, key=lambda n: _scored[n])}**.",
    )
display(Markdown("\n".join(_lines)))

# %% [markdown] tags=[]
# **解读。** 上述两种排名的依据不同，结果不必一致。平均 IC 衡量信号将下个月收益从高到低排序的能力。净夏普比率衡量持有该排名对应的组合并支付调仓成本后还留下什么。一个信号排序表现很好，也可能最终输给完全不使用信号的规则：做出排名不花钱，按排名交易却在每次调仓时都要付费。
#
# 等权策略提供了参照：它持有全部资产，每月只需将偏离的权重调回 $1/N$，因此成本前后的夏普比率几乎相同。主动策略每月重新选出前 N 名，必须为相邻两份名单的全部变动付费。年化收益率受到的拖累等于成本费率乘以交易比例，因此与换手率成正比。夏普比率的下降则是收益拖累除以策略自身波动率，两者的次序可能不同：交易量相同的两个策略，较稳定的那个损失的夏普比率反而更多。
#
# 即使信号的 IC 接近零或为负，它仍可能得到不错的净夏普比率；排名能力并非唯一可能的来源。从同一资产池选前 N 只建立纯多头组合，无论信号怎样排序，都能获得该资产池的大部分整体收益。已实现波动率较低，也能在收益毫无提高的情况下推高夏普比率。IC 列和夏普列回答的是两个问题。第 17 和 18 章将通过带换手惩罚的目标函数及交易约束来应对这些差别。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **排名得分与组合结果衡量不同的事情。** 平均 IC 表明信号对横截面的排序能力，净夏普比率则描述持有相应组合、扣除成本后的收益表现。上表显示，即使使用相同的八个验证折，两种排名也可能相差甚远。
# 2. **两者的分歧来自交易。** 成本根据相邻两期权重向量之差收取，因此当单边费率固定时，策略损失的*收益率*与交易量成正比；损失的*夏普比率*则是收益损失除以自身波动率。交易量相同，较稳定的策略损失的比率更大。等权策略每月只交易偏离 $1/N$ 的部分；每月重选前 N 名的策略却可能换掉大部分持仓。
# 3. **将交易成本纳入目标函数。** 正则化控制系数大小，不直接控制仓位变化，因此惩罚后的拟合并不一定对应低换手组合。要使排序信号在这一成本水平下仍值得交易，需要带换手惩罚的目标函数和交易约束（*第 17、18 章*）。
#
# **后续阅读**：*第 16 章*介绍生产级回测，包括符合实际的成交
# 建模。*第 17 章*进一步讨论带换手约束的组合构建，*第 18 章*再加入交易成本建模。
