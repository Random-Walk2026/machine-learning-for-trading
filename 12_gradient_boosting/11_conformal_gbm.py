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
# <a id="conformal-prediction-for-gradient-boosting-models"></a>
#
# # 梯度提升模型的保形预测
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.5 节**：从模型解释到不确定性与稳健性
#
# > **运行环境**：在 CPU 上运行 `ml4t`。LightGBM 模型使用确定性的 CPU 设置并固定线程数。GPU 训练可能更快，但即使固定随机种子，并行累加直方图也无法保证结果逐比特复现。
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本演示如何对 GBM 使用**保形预测**来量化不确定性，同时检验当金融观测在时间上存在依赖时，哪些情况下有限样本覆盖保证会减弱。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 从头实现适用于 GBM 回归的分割保形预测
# - 评估 ETF、加密资产与期货三个资产类别的覆盖情况
# - 针对非平稳环境实现 CQR 和 ACI 两种扩展
# - 比较分割保形、QR、CQR 和 ACI 的区间表现
# - 将保形区间宽度用作决定仓位大小的信号
#
# **前置条件**：需要 `case_studies/{etfs,crypto_perps_funding,cme_futures}/features/` 中的特征数据集。
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **第 12.5 节**：用保形预测量化不确定性，将 SHAP 漂移监测与保形反馈结合
# - **第 8 章**：特征工程（输入数据）
# - **第 19 章**：考虑不确定性的仓位规模设定
# - **相关笔记本**：`08_shap_analysis`（漂移检测）、`09_xai_limitations`（模型解释的局限）

# %% [markdown] tags=[]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %% tags=[]
# 中文说明
# GBM 的保形预测：为金融预测构建预测区间。
"""Conformal Prediction for GBMs - construct prediction intervals for financial forecasts."""

import warnings

# 先加载 lightgbm，再加载任何会导入 scikit-learn 的模块，包括 ml4t.diagnostic。整个进程使用最先加载的 OpenMP 运行库；在 macOS ARM64 上，顺序错误会使 LightGBM 下一次多线程拟合触发段错误。
import lightgbm as lgb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series

# 使用数组和 eval_set 拟合时，LightGBM 会记录自动生成的特征名，而预测用的数组没有可供比较的特征名，因此 sklearn 每次预测都会发出警告。仅过滤这条消息，保留同类其他警告；拟合与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

from utils.modeling import fold_temporal_frame, load_modeling_dataset, temporal_fold_index
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0  # 0 = all symbols
CONFORMAL_ALPHA = 0.10  # 90% 预测区间
SEED = 42
NUM_THREADS = 4
REFERENCE_INTERVAL_WIDTH = 0.20  # 事先固定的不确定性预算


# %% tags=[]
set_global_seeds(SEED)
CAL_FRACTION = 0.2  # 用 20% 的数据作校准集

# %% [markdown] tags=[]
# <a id="2-conformal-prediction-framework"></a>
#
# ## 2. 保形预测框架
#
# **分割保形预测**（Vovk 等，2005；Lei 等，2018）：
#
# 给定训练数据 $(X_1, Y_1), \ldots, (X_n, Y_n)$：
#
# 1. **分割**为专用于拟合的训练集 $D_{\text{train}}$ 与校准集 $D_{\text{cal}}$。
# 2. **训练**模型 $\hat{f}$，使用的数据为 $D_{\text{train}}$。
# 3. **计算**残差 $R_i = |Y_i - \hat{f}(X_i)|$，其中 $(X_i, Y_i) \in D_{\text{cal}}$。
# 4. **顺序统计量**：取 $k = \min\{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil,
#    n_{\text{cal}}\}$，并令 $\hat{q} = R_{(k)}$。
# 5. **预测区间**：$C(X_{\text{new}}) = [\hat{f}(X_{\text{new}}) - \hat{q}, \hat{f}(X_{\text{new}}) + \hat{q}]$。
#
# **保证**：对于可交换数据，有 $P(Y_{\text{new}} \in C(X_{\text{new}})) \geq 1 - \alpha$。


# %% tags=[]
def embargo_steps_from_buffer(label_buffer: str, dates: np.ndarray) -> int:
    # 中文说明
    # 按实际观测日历，将标签期限换算为决策时点的步数。
    """Convert a label horizon to decision-time steps on the observed calendar."""
    unit = label_buffer[-1].upper()
    value = int(label_buffer[:-1])
    unit_ns = {"D": 86_400_000_000_000, "H": 3_600_000_000_000}
    if unit not in unit_ns:
        raise ValueError(f"Unsupported label buffer: {label_buffer}")

    unique_dates = np.unique(dates.astype("datetime64[ns]"))
    median_step_ns = int(
        np.median(np.diff(unique_dates).astype("timedelta64[ns]").astype(np.int64))
    )
    return max(1, int(np.ceil(value * unit_ns[unit] / median_step_ns)))


# %% [markdown] tags=[]
# <a id="purged-calibration-split"></a>
#
# ### 带隔离期的校准集划分
#
# 将训练集中最后 `CAL_FRACTION` 比例的不重复时间戳用作校准集。在校准集前剔除至少一个完整标签期限内的观测，使专用训练集的任何前瞻标签都不会跨入校准期。按时间戳分组还能确保面板中同一天的所有观测都落在各条划分边界的同一侧。


# %% tags=[]
def chronological_calibration_masks(
    dates: np.ndarray, cal_frac: float, embargo_steps: int
) -> tuple[np.ndarray, np.ndarray, np.datetime64, np.datetime64]:
    # 中文说明
    # 返回专用训练集与校准集的掩码，两者之间设有隔离期。
    """Return proper-training and calibration masks separated by an embargo."""
    normalized_dates = dates.astype("datetime64[ns]")
    unique_dates = np.unique(normalized_dates)
    n_cal_dates = max(1, int(np.ceil(len(unique_dates) * cal_frac)))
    cal_start_idx = len(unique_dates) - n_cal_dates
    proper_end_idx = cal_start_idx - embargo_steps - 1
    if proper_end_idx < 0:
        raise ValueError("Not enough timestamps for calibration after applying the embargo")

    proper_end = unique_dates[proper_end_idx]
    cal_start = unique_dates[cal_start_idx]
    return normalized_dates <= proper_end, normalized_dates >= cal_start, proper_end, cal_start


# %% [markdown] tags=[]
# <a id="exact-finite-sample-order-statistic"></a>
#
# ### 精确的有限样本顺序统计量
#
# 保形修正直接选取排序后排在第 $k$ 位的分数。把有限样本修正后的比例传给采用插值的分位数接口，可能取到下一个次序的值。


# %% tags=[]
def conformal_order_statistic(scores: np.ndarray, alpha: float) -> float:
    # 中文说明
    # 返回有限样本下排名第 k 的精确保形分数，排名从 1 开始。
    """Return the exact finite-sample conformal score at one-based rank k."""
    values = np.asarray(scores)
    if values.size == 0:
        raise ValueError("Conformal calibration requires at least one score")
    rank = min(int(np.ceil((values.size + 1) * (1 - alpha))), values.size)
    return float(np.partition(values, rank - 1)[rank - 1])


# %% [markdown] tags=[]
# <a id="split-conformal-estimator"></a>
#
# ### 分割保形估计器


# %% tags=[]
class ConformalRegressor:
    # 中文说明
    # 适用于任意回归模型的分割保形预测封装。
    """Split conformal prediction wrapper for any regression model."""

    def __init__(self, model_factory, alpha: float = 0.10, cal_frac: float = 0.2):
        self.model_factory = model_factory
        self.alpha = alpha
        self.cal_frac = cal_frac
        self.model = None
        self.conformal_width = None
        self.calibration_residuals = None

    def fit(self, X, y, dates, label_buffer: str) -> "ConformalRegressor":
        self.embargo_steps = embargo_steps_from_buffer(label_buffer, dates)
        proper_mask, cal_mask, proper_end, cal_start = chronological_calibration_masks(
            dates, self.cal_frac, self.embargo_steps
        )
        X_proper, X_cal = X[proper_mask], X[cal_mask]
        y_proper, y_cal = y[proper_mask], y[cal_mask]
        self.model = self.model_factory()
        self.model.fit(X_proper, y_proper)
        y_cal_pred = self.model.predict(X_cal)
        residuals = np.abs(y_cal - y_cal_pred)
        self.calibration_residuals = residuals
        self.conformal_width = conformal_order_statistic(residuals, self.alpha)
        self.calibration_bounds = (proper_end, cal_start)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        y_pred = self.model.predict(X)
        lower = y_pred - self.conformal_width
        upper = y_pred + self.conformal_width
        return y_pred, lower, upper


# %% [markdown] tags=[]
# <a id="deterministic-lightgbm-parameters"></a>
#
# ### 使用确定性计算的 LightGBM 参数

# %% tags=[]
from sklearn.base import BaseEstimator, RegressorMixin


def deterministic_lgb_parameters(objective: str, alpha: float | None = None) -> dict:
    # 中文说明
    # 构建本笔记本所有模型共用的固定 CPU 配置。
    """Build the fixed CPU configuration used by every model in this notebook."""
    params = {
        "objective": objective,
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "verbose": -1,
        "seed": SEED,
        "data_random_seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": NUM_THREADS,
        "device_type": "cpu",
    }
    if alpha is not None:
        params["alpha"] = alpha
    return params


# %% [markdown] tags=[]
# <a id="lightgbm-estimator-wrapper"></a>
#
# ### LightGBM 估计器封装


# %% tags=[]
class LGBWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, n_rounds=200):
        self.n_rounds = n_rounds
        self.model_ = None

    def fit(self, X, y):
        params = deterministic_lgb_parameters("regression")
        train_data = lgb.Dataset(X, label=y)
        self.model_ = lgb.train(params, train_data, num_boost_round=self.n_rounds)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# %% [markdown] tags=[]
# <a id="wrapper-factory"></a>
#
# ### 创建封装对象的工厂函数


# %% tags=[]
def lgb_model_factory():
    return LGBWrapper(n_rounds=200)


# %% [markdown] tags=[]
# <a id="3-load-multi-asset-data"></a>
#
# ## 3. 加载多资产数据
#
# 比较三个资产类别的保形预测覆盖率，它们具有不同的收益分布与信噪比。

# %% tags=[]
ASSET_CONFIGS = [
    ("etfs", "fwd_ret_21d", "ETF"),
    ("crypto_perps_funding", "fwd_ret_8h", "Crypto"),
    ("cme_futures", "fwd_ret_5d", "Futures"),
]


# %% [markdown] tags=[]
# <a id="resolve-canonical-modeling-inputs"></a>
#
# ### 定位标准建模输入
#
# 加载器将各案例的金融特征、模型衍生特征与标签产物合并。计算横截面 IC 时，复合实体键能保留面板的全部维度，包括 CME 产品及其合约位置。加载器合并后的数据框中，第 0 折的时序列只用来占据预定的字段位置。因此，下文为每一折删除这些列，再关联该折专门拟合得到的时序状态。


# %% tags=[]
def replace_temporal_state(mds, temporal, fold_id: int) -> pl.DataFrame:
    # 中文说明
    # 用指定折的时序状态替换加载器用于占位的字段。
    """Replace the loader's schema placeholder with one fold's temporal state."""
    frame = mds.dataset
    if temporal is None:
        return frame
    fold_temporal = fold_temporal_frame(
        temporal, fold_id, temporal_keys=mds.temporal_keys, schema=frame.schema
    )
    if fold_temporal.is_empty():
        raise ValueError(f"Temporal artifact has no rows for fold {fold_id}")
    return frame.drop(mds.temporal_feature_names).join(
        fold_temporal, on=mds.temporal_keys, how="left"
    )


# %% [markdown] tags=[]
# <a id="checking-the-outer-purge"></a>
#
# ### 检查外层隔离期
#
# 上面的校准集划分自行建立隔离期，因此这条边界天然隔离。外层的训练与验证边界则取自案例研究的标准划分，本笔记本只负责使用。因此，“每条边界都预留完整的标签期限”是对输入文件提出的要求，不能由这里的实现自动保证。
#
# 值得实际检查这一条件。如果某个划分文件不再预留完整期限，训练集中的前瞻标签可能要到验证期内才会确定，但下文算出的覆盖率仍可能看起来合理。检查时统计两条边界之间面板实际出现的时间戳个数，因为当日历存在缺口时，标签期限必须用这种观测步数表示。


# %% tags=[]
def outer_purge_steps(unique_dates: np.ndarray, train_end, val_start) -> int:
    # 中文说明
    # 严格落在训练结束与验证开始两个时点之间的观测时间戳。
    """Observed timestamps strictly between the end of training and the start of validation."""
    return int(((unique_dates > train_end) & (unique_dates < val_start)).sum())


# %% [markdown] tags=[]
# <a id="fold-specific-arrays"></a>
#
# ### 按折生成数组
#
# 转换为数组前，先对合并后的数据框排序，使各次确定性 CPU 拟合的行次序、特征次序和完整时间戳分组保持稳定。用日期掩码而非行号切分，确保面板中同一时间戳的全部观测都在边界同侧。如果按行号切开多资产面板，同一个决策日期可能被分进训练集和验证集两边，造成同一时点的数据泄漏，问题远不止隔离期太短。


# %% tags=[]
def build_fold_arrays(mds, split: dict, temporal: pl.DataFrame | None) -> dict:
    # 中文说明
    # 用该折自身学得的时序状态，构建一个标准数据折。
    """Build one canonical fold with its own temporal learned state."""
    frame = replace_temporal_state(mds, temporal, int(split["fold"]))

    entity = pl.concat_str(
        [pl.col(col).cast(pl.String) for col in mds.entity_cols], separator="|"
    ).alias("__entity")
    frame = frame.filter(pl.col(mds.label_col).is_finite()).with_columns(entity)
    frame = frame.sort([mds.date_col, "__entity"])
    dates = frame[mds.date_col].to_numpy()
    train_start, train_end, val_start, val_end = (
        np.datetime64(split[key].to_datetime64())
        for key in ("train_start", "train_end", "val_start", "val_end")
    )
    embargo_steps = embargo_steps_from_buffer(mds.label_buffer, dates)
    purge_steps = outer_purge_steps(np.unique(dates.astype("datetime64[ns]")), train_end, val_start)
    if purge_steps < embargo_steps:
        raise ValueError(
            f"fold {int(split['fold'])}: {purge_steps} timestamp(s) lie between the training "
            f"end {train_end} and the validation start {val_start}, short of the "
            f"{embargo_steps} that a {mds.label_buffer} label horizon needs. A forward label "
            f"from training resolves inside validation, so the coverage below would be "
            f"measured on leaked outcomes."
        )
    train_mask = (dates >= train_start) & (dates <= train_end)
    val_mask = (dates >= val_start) & (dates <= val_end)
    X = frame.select(mds.feature_names).to_numpy()
    return {
        "fold": int(split["fold"]),
        "X_train": X[train_mask],
        "y_train": frame[mds.label_col].to_numpy()[train_mask],
        "dates_train": dates[train_mask],
        "X_val": X[val_mask],
        "y_val": frame[mds.label_col].to_numpy()[val_mask],
        "dates_val": dates[val_mask],
        "symbols_val": frame["__entity"].to_numpy()[val_mask],
        "embargo_steps": embargo_steps,
        "purge_steps": purge_steps,
    }


# %% [markdown] tags=[]
# 每份时序产物都必须包含所请求的全部标准折 ID。这一显式映射使每份数据划分记录都能追溯到为该折拟合的特征状态。


# %% tags=[]
processed_datasets = {}

for cs_id, label, display_name in ASSET_CONFIGS:
    try:
        mds = load_modeling_dataset(cs_id, label, max_symbols=MAX_SYMBOLS)
        temporal = mds.temporal_by_fold
        requested_splits = mds.splits[:5]
        if temporal is not None:
            available_folds = set(
                temporal_fold_index(temporal, mds.date_col)["fold"].unique().to_list()
            )
            required_folds = {int(split["fold"]) for split in requested_splits}
            if not required_folds.issubset(available_folds):
                raise ValueError(
                    f"Missing temporal folds: {sorted(required_folds - available_folds)}"
                )

        fold_data = [build_fold_arrays(mds, split, temporal) for split in requested_splits]
        processed_datasets[display_name] = {
            "fold_data": fold_data,
            "feature_cols": mds.feature_names,
            "label_buffer": mds.label_buffer,
        }
        tightest = min(fold["purge_steps"] for fold in fold_data)
        # 显示文字：`{display_name}`：`{len(fold_data)}` 份与相应折匹配的矩阵（`{len(mds.feature_names)}` 个特征；隔离期=`{mds.label_buffer}`）；最短外层隔离为 `{tightest}` 步，要求至少 `{fold_data[0]['embargo_steps']}` 步
        print(
            f"  {display_name}: {len(fold_data)} fold-aware matrices "
            f"({len(mds.feature_names)} features; embargo={mds.label_buffer}); "
            f"tightest outer purge {tightest} step(s) against {fold_data[0]['embargo_steps']} "
            f"required"
        )
    except FileNotFoundError as missing:
        # 唯一允许的缺失情况：读者尚未构建这个案例的输入数据。
        # 显示文字：`{display_name}`：跳过，尚未构建输入（`{missing}`）
        print(f"  {display_name}: skipped, inputs not built ({missing})")

if not processed_datasets:
    raise RuntimeError(
        "no asset class loaded - every one was skipped. A conformal interval needs a fitted "
        "model, so there is nothing below this cell to render."
    )
# 显示文字：已加载 `{len(processed_datasets)}` 个资产类别
print(f"\nLoaded {len(processed_datasets)} asset classes")

# %% [markdown] tags=[]
# <a id="4-conformal-prediction-evaluation"></a>
#
# ## 4. 评估保形预测
#
# 使用各案例研究中位于留出期之前的标准前向滚动折。上文已逐一检查每条外层训练与验证边界是否满足 `setup.yaml` 设定的标签期限；每个训练折内部的校准划分也在自身边界上设置相同长度的隔离期。预先指定的留出集不参与模型拟合、校准、方法比较或结果解读。


# %% [markdown] tags=[]
# 每折以标准训练窗口为基础拟合模型，在该窗口内第二次剔除边界附近的样本后进行校准，再在相应的验证日期上评估一次。


# %% tags=[]
def run_conformal_splits(
    fold_data: list[dict],
    label_buffer: str,
    alpha: float,
    n_splits: int,
) -> list[dict]:
    fold_results = []

    for fold in fold_data[:n_splits]:
        if len(fold["X_train"]) < 200 or len(fold["X_val"]) < 50:
            continue

        conformal = ConformalRegressor(lgb_model_factory, alpha=alpha)
        conformal.fit(fold["X_train"], fold["y_train"], fold["dates_train"], label_buffer)
        y_pred, lower, upper = conformal.predict(fold["X_val"])
        fold_results.append(
            {
                "y_true": fold["y_val"],
                "y_pred": y_pred,
                "dates": fold["dates_val"],
                "symbols": fold["symbols_val"],
                "lower": lower,
                "upper": upper,
                "half_width": conformal.conformal_width,
                "fold": fold["fold"],
                "embargo_steps": conformal.embargo_steps,
            }
        )
    return fold_results


# %% [markdown] tags=[]
# <a id="cross-sectional-information-coefficient"></a>
#
# ### 横截面信息系数


# %% tags=[]
def mean_cross_sectional_ic(dates, symbols, predictions, returns) -> float:
    # 中文说明
    # 以唯一的时间戳与实体组合为键，逐日计算 Spearman IC 后取均值。
    """Compute mean per-date Spearman IC on unique timestamp-entity keys."""
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": predictions})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": returns})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# %% [markdown] tags=[]
# <a id="metric-aggregation"></a>
#
# ### 汇总指标


# %% tags=[]
def summarize_conformal_results(results: list[dict], alpha: float) -> dict | None:
    if not results:
        return None

    y_true_all = np.concatenate([r["y_true"] for r in results])
    y_pred_all = np.concatenate([r["y_pred"] for r in results])
    dates_all = np.concatenate([r["dates"] for r in results])
    symbols_all = np.concatenate([r["symbols"] for r in results])
    lower_all = np.concatenate([r["lower"] for r in results])
    upper_all = np.concatenate([r["upper"] for r in results])

    coverage = ((y_true_all >= lower_all) & (y_true_all <= upper_all)).mean()
    ic = mean_cross_sectional_ic(dates_all, symbols_all, y_pred_all, y_true_all)
    avg_width = np.mean(upper_all - lower_all)

    return {
        "coverage": coverage,
        "target_coverage": 1 - alpha,
        "coverage_error": abs(coverage - (1 - alpha)),
        "ic": ic,
        "avg_width": avg_width,
        "n_samples": len(y_true_all),
        "results": results,
    }


# %% [markdown] tags=[]
# <a id="conformal-evaluation-wrapper"></a>
#
# ### 封装保形预测评估


# %% tags=[]
def evaluate_conformal(
    fold_data: list[dict],
    label_buffer: str,
    alpha: float = 0.10,
    n_splits: int = 5,
) -> dict | None:
    results = run_conformal_splits(
        fold_data,
        label_buffer,
        alpha=alpha,
        n_splits=n_splits,
    )
    return summarize_conformal_results(results, alpha)


# %% tags=[]
all_metrics = {}

for asset_name, data in processed_datasets.items():
    metrics = evaluate_conformal(
        data["fold_data"],
        data["label_buffer"],
        alpha=CONFORMAL_ALPHA,
        n_splits=5,
    )
    if metrics:
        all_metrics[asset_name] = metrics

# %% tags=[]
eval_df = pl.DataFrame(
    [
        {
            "symbol": name,
            "coverage": round(m["coverage"], 3),
            "target": round(m["target_coverage"], 2),
            "coverage_error": round(m["coverage_error"], 3),
            "IC": round(m["ic"], 3),
            "interval_width": round(m["avg_width"], 5),
            "n_samples": m["n_samples"],
        }
        for name, m in all_metrics.items()
    ]
)
eval_df

# %% [markdown] tags=[]
# **解读**：即使保留了完整的时间戳组，隔离期也覆盖完整标签期限，上表中的覆盖率仍未恰好达到名义目标：一个资产类别超过目标，其余均低于目标。有限样本保证以校准残差和验证残差之间具备可交换性为前提。金融残差会随时间改变，上述前向滚动结果说明仍需检验经验覆盖率。两列应分别解读：覆盖率最接近目标的资产类别并非 IC 最高者，任何一列都不能推断另一列。

# %% [markdown] tags=[]
# <a id="5-coverage-visualization"></a>
#
# ## 5. 覆盖率可视化


# %% tags=[]
def label_coverage_bars(ax, bars, values) -> None:
    # 中文说明
    # 在覆盖率柱形上方紧邻柱顶处标出百分比。
    """Place percentage labels immediately above coverage bars."""
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{value:.1%}",
            ha="center",
        )


assets = list(all_metrics.keys())
coverages = [all_metrics[a]["coverage"] for a in assets]
ics = [all_metrics[a]["ic"] for a in assets]


# %% [markdown] tags=[]
# 两幅图将区间校准与预测排序能力分开：以名义目标评判经验覆盖率，以代表零信息的基准评判 IC。


# %% tags=[]
if all_metrics:
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"])

    ax1 = axes[0]
    bars = ax1.bar(assets, coverages, color=COLORS["blue"])
    ax1.axhline(
        1 - CONFORMAL_ALPHA,
        linestyle="--",
        color=COLORS["amber"],
        linewidth=1.5,
    )
    # 显示文字：经验覆盖率（%）
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_ylim(0, 1)
    format_pct_axis(ax1)
    # 显示文字：各资产类别的经验覆盖率
    # 显示文字：名义目标 `{1 - CONFORMAL_ALPHA:.0%}`；设置隔离期的前向滚动验证
    add_message_title(
        ax1,
        "Empirical coverage by asset class",
        subtitle=f"Nominal target {1 - CONFORMAL_ALPHA:.0%}; purged walk-forward validation",
    )
    label_coverage_bars(ax1, bars, coverages)

    ax2 = axes[1]
    ax2.bar(assets, ics, color=COLORS["slate"])
    ax2.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)
    # 显示文字：日度 Spearman IC 的均值
    ax2.set_ylabel("Mean daily Spearman IC")
    # 显示文字：各资产类别的日均秩 IC
    # 显示文字：相同验证折上的横截面 IC
    add_message_title(
        ax2,
        "Mean daily rank IC by asset class",
        subtitle="Cross-sectional IC on the same validation folds",
    )

    # 显示文字：两幅柱状图上下排列，共用资产类别坐标轴。上图在各资产类别的经验覆盖率柱上标出数值，并画线表示名义目标。下图绘制相同折上的日均 Spearman IC，参考线位于零。
    show_with_alt(
        fig,
        "Two bar panels stacked on a shared asset-class axis. Above: empirical coverage "
        "per asset class, each bar labelled, against a line at the nominal target. "
        "Below: mean daily Spearman IC for the same folds, against a line at zero.",
    )

# %% [markdown] tags=[]
# <a id="6-conformal-variants-split-cqr-and-adaptive"></a>
#
# ## 6. 保形预测的变体：分割保形、CQR 与自适应方法
#
# | 方法 | 核心思路 | 优势 | 局限 |
# |--------|-----------|----------|------------|
# | **分割保形** | 校准绝对残差 | 在可交换性成立时，提供有限样本覆盖保证 | 区间对称 |
# | **分位数回归（QR）** | 直接学习上下界分位数 | 区间可以不对称 | 缺少有限样本保证 |
# | **保形化分位数回归（CQR）** | 分位数模型加保形校准 | 兼具非对称区间与校准 | 需要两个模型和单独的校准集 |
# | **自适应保形推断（ACI）** | 在线更新未覆盖率目标 | 跟踪市场状态变化 | 对在线更新的超参数敏感 |

# %% [markdown] tags=[]
# 下节专门使用 ETF 验证折，图题、覆盖率表下方的解读以及要点回顾说的都是它。因此这里明确指定资产类别，以免采用恰好最先加载的那类资产。

# %% tags=[]
COMPARISON_ASSET = "ETF"

if processed_datasets:
    if COMPARISON_ASSET not in processed_datasets:
        raise RuntimeError(
            f"the method comparison is written about {COMPARISON_ASSET} results, and only "
            f"{sorted(processed_datasets)} loaded. Build case_studies/etfs/ features, or change "
            f"COMPARISON_ASSET and the interpretation below together - the prose reads one "
            f"specific fold and does not transfer."
        )
    test_asset = COMPARISON_ASSET
    test_data = processed_datasets[test_asset]
    comparison_fold = test_data["fold_data"][0]

    X_tr = comparison_fold["X_train"]
    y_tr = comparison_fold["y_train"]
    dates_tr = comparison_fold["dates_train"]
    X_te = comparison_fold["X_val"]
    y_te = comparison_fold["y_val"]
    dates_te = comparison_fold["dates_val"]
    symbols_te = comparison_fold["symbols_val"]

    conformal = ConformalRegressor(lgb_model_factory, alpha=CONFORMAL_ALPHA)
    conformal.fit(X_tr, y_tr, dates_tr, test_data["label_buffer"])
    y_pred_conf, lower_conf, upper_conf = conformal.predict(X_te)

    coverage_conf = ((y_te >= lower_conf) & (y_te <= upper_conf)).mean()
    width_conf = np.mean(upper_conf - lower_conf)

# %% [markdown] tags=[]
# <a id="train-quantile-regression-models"></a>
#
# ### 训练分位数回归模型


# %% tags=[]
def train_quantile_model(X: np.ndarray, y: np.ndarray, alpha: float, n_rounds: int = 200):
    # 中文说明
    # 在 CPU 上以确定性配置拟合 LightGBM 分位数模型。
    """Fit a deterministic CPU LightGBM quantile model."""
    train_data = lgb.Dataset(X, label=y)
    return lgb.train(
        deterministic_lgb_parameters("quantile", alpha),
        train_data,
        num_boost_round=n_rounds,
    )


# %% [markdown] tags=[]
# 未经校准的基准方法在完整的外层训练窗口上拟合两个分位数。它完全接触不到验证折；该折用于比较方法，不能提供最终留出集上的估计。


# %% tags=[]
if processed_datasets:
    lower_q = CONFORMAL_ALPHA / 2
    upper_q = 1 - CONFORMAL_ALPHA / 2
    n_rounds = 200

    model_lower = train_quantile_model(X_tr, y_tr, lower_q, n_rounds)
    model_upper = train_quantile_model(X_tr, y_tr, upper_q, n_rounds)

    lower_qr = model_lower.predict(X_te)
    upper_qr = model_upper.predict(X_te)

    coverage_qr = ((y_te >= lower_qr) & (y_te <= upper_qr)).mean()
    width_qr = np.mean(upper_qr - lower_qr)

# %% [markdown] tags=[]
# <a id="conformalized-quantile-regression-cqr"></a>
#
# ### 保形化分位数回归（CQR）
#
# $$s_i = \max\left(\hat{q}_{\ell}(x_i) - y_i,\ y_i - \hat{q}_{u}(x_i)\right), \quad
# \hat{q}_{\mathrm{cqr}} = Q_{1-\alpha}(s)$$
#
# $$C_{\mathrm{CQR}}(x) = [\hat{q}_{\ell}(x) - \hat{q}_{\mathrm{cqr}},\ \hat{q}_{u}(x) + \hat{q}_{\mathrm{cqr}}]$$

# %% tags=[]
if processed_datasets:
    cqr_embargo_steps = embargo_steps_from_buffer(test_data["label_buffer"], dates_tr)
    proper_mask, cal_mask, cqr_train_end, cqr_cal_start = chronological_calibration_masks(
        dates_tr, CAL_FRACTION, cqr_embargo_steps
    )
    X_tr_q, y_tr_q = X_tr[proper_mask], y_tr[proper_mask]
    X_cal_q, y_cal_q = X_tr[cal_mask], y_tr[cal_mask]

    model_lower_cqr = train_quantile_model(X_tr_q, y_tr_q, lower_q, n_rounds)
    model_upper_cqr = train_quantile_model(X_tr_q, y_tr_q, upper_q, n_rounds)

    lower_cal = model_lower_cqr.predict(X_cal_q)
    upper_cal = model_upper_cqr.predict(X_cal_q)
    cqr_scores = np.maximum(lower_cal - y_cal_q, y_cal_q - upper_cal)

    cqr_qhat = conformal_order_statistic(cqr_scores, CONFORMAL_ALPHA)

# %% tags=[]
if processed_datasets:
    lower_cqr = model_lower_cqr.predict(X_te) - cqr_qhat
    upper_cqr = model_upper_cqr.predict(X_te) + cqr_qhat

    coverage_cqr = ((y_te >= lower_cqr) & (y_te <= upper_cqr)).mean()
    width_cqr = np.mean(upper_cqr - lower_cqr)


# %% [markdown] tags=[]
# <a id="adaptive-conformal-inference-aci"></a>
#
# ### 自适应保形推断（ACI）
#
# ACI 在线更新实际使用的未覆盖率目标，并利用滚动残差缓冲区重新计算区间宽度。前瞻标签必须经过完整预测期限，实际结果才能进入缓冲区。


# %% tags=[]
def compute_adaptive_intervals(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: np.ndarray,
    cal_scores: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.01,
    window: int = 250,
    label_horizon_steps: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = list(cal_scores[-window:])
    alpha_t = alpha
    alpha_path = np.empty_like(y_pred)
    lower = np.empty_like(y_pred)
    upper = np.empty_like(y_pred)
    normalized_dates = dates.astype("datetime64[ns]")

    unique_dates = np.unique(normalized_dates)
    for date_idx, timestamp in enumerate(unique_dates):
        if date_idx >= label_horizon_steps:
            matured_timestamp = unique_dates[date_idx - label_horizon_steps]
            matured_mask = normalized_dates == matured_timestamp
            misses = (y_true[matured_mask] < lower[matured_mask]) | (
                y_true[matured_mask] > upper[matured_mask]
            )
            alpha_t = float(np.clip(alpha_t + gamma * (alpha - misses.mean()), 0.01, 0.30))
            scores.extend(np.abs(y_true[matured_mask] - y_pred[matured_mask]))
            if len(scores) > window:
                scores = scores[-window:]

        date_mask = normalized_dates == timestamp
        q_t = conformal_order_statistic(np.asarray(scores), alpha_t)
        lower[date_mask] = y_pred[date_mask] - q_t
        upper[date_mask] = y_pred[date_mask] + q_t
        alpha_path[date_mask] = alpha_t

    return lower, upper, alpha_path


# %% tags=[]
if processed_datasets:
    lower_aci, upper_aci, alpha_path = compute_adaptive_intervals(
        y_pred_conf,
        y_te,
        dates_te,
        conformal.calibration_residuals,
        alpha=CONFORMAL_ALPHA,
        gamma=0.01,
        window=250,
        label_horizon_steps=conformal.embargo_steps,
    )
    coverage_aci = ((y_te >= lower_aci) & (y_te <= upper_aci)).mean()
    width_aci = np.mean(upper_aci - lower_aci)

# %% tags=[]
comparison_df = (
    pl.DataFrame(
        {
            "method": [
                "Split Conformal",
                "Quantile Regression",
                "Conformalized Quantile (CQR)",
                "Adaptive Conformal (ACI)",
                "Target",
            ],
            "coverage": [
                round(coverage_conf, 3),
                round(coverage_qr, 3),
                round(coverage_cqr, 3),
                round(coverage_aci, 3),
                round(1 - CONFORMAL_ALPHA, 2),
            ],
            "interval_width": [
                round(width_conf, 5),
                round(width_qr, 5),
                round(width_cqr, 5),
                round(width_aci, 5),
                None,
            ],
        }
    )
    if processed_datasets
    else pl.DataFrame()
)
comparison_df

# %% tags=[]
# 共享同一个子样本的可视化索引
if processed_datasets:
    unique_symbols, symbol_counts = np.unique(symbols_te, return_counts=True)
    display_symbol = unique_symbols[np.argmax(symbol_counts)]
    symbol_idx = np.flatnonzero(symbols_te == display_symbol)
    n_show = min(200, len(symbol_idx))
    idx = symbol_idx[-n_show:]
    x_dates = dates_te[idx]

# %% tags=[]
if processed_datasets:
    methods = [
        ("Split conformal", lower_conf, upper_conf, COLORS["slate"]),
        ("Quantile regression", lower_qr, upper_qr, COLORS["amber"]),
        ("Conformalized quantile", lower_cqr, upper_cqr, COLORS["neutral"]),
        ("Adaptive conformal", lower_aci, upper_aci, COLORS["blue"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"], sharex=True, sharey=True)
    for ax, (method, lower, upper, color) in zip(axes.flat, methods, strict=True):
        ax.fill_between(x_dates, 100 * lower[idx], 100 * upper[idx], alpha=0.18, color=color)
        ax.scatter(x_dates, 100 * y_te[idx], s=5, color=COLORS["blue"], zorder=3)
        # 显示文字：`{display_symbol}`；最后 `{n_show}` 个验证日期
        add_message_title(ax, method, subtitle=f"{display_symbol}; final {n_show} validation dates")
        # 显示文字：前瞻收益率（%）
        ax.set_ylabel("Forward return (%)")
    for ax in axes[-1]:
        # 显示文字：验证日期
        ax.set_xlabel("Validation date")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    # 显示文字：`{test_asset}` 的预测区间随时间的变化
    fig.suptitle(
        f"Prediction intervals through time, {test_asset}",
        x=0.01,
        ha="left",
    )
    # 显示文字：四幅图按两行两列排列，共用横纵坐标，每幅图对应一种区间方法。阴影带表示最后一段验证日期中该方法的预测区间，叠加的点表示实际前瞻收益。
    show_with_alt(
        fig,
        "A two-by-two grid of panels sharing both axes, one per interval method. Each "
        "panel shades the method's prediction interval as a band across the final "
        "validation dates, with the realized forward returns overlaid as points.",
    )

# %% tags=[]
if processed_datasets:
    fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
    ax.plot(x_dates, alpha_path[idx], color=COLORS["slate"], linewidth=1.8)
    ax.axhline(CONFORMAL_ALPHA, color=COLORS["amber"], linestyle="--", linewidth=1.5)
    # 显示文字：验证日期
    ax.set_xlabel("Validation date")
    # 显示文字：未覆盖率目标 $\alpha_t$
    ax.set_ylabel(r"Miscoverage target $\alpha_t$")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    # 显示文字：自适应未覆盖率目标随时间的变化
    # 显示文字：`{display_symbol}`；名义未覆盖率 `{CONFORMAL_ALPHA:.0%}`
    add_message_title(
        ax,
        "Adaptive miscoverage target through time",
        subtitle=f"{display_symbol}; nominal miscoverage {CONFORMAL_ALPHA:.0%}",
    )
    # 显示文字：横轴为验证日期，实线为自适应未覆盖率目标，虚线表示名义水平。阶梯变化标记一个前瞻结果到期并可观测的时点。
    show_with_alt(
        fig,
        "The adaptive miscoverage target against validation date, drawn against a dashed "
        "line at the nominal level, with the steps showing where an outcome matured.",
    )

# %% [markdown] tags=[]
# **解读**（设有隔离期的 2023 年 ETF 验证折），针对上表逐项考察：
# - 分割保形的覆盖率低于目标最多，表明下一阶段的残差状态急变时，固定的校准分位数可能失效。
# - 分位数回归的区间最窄，覆盖率仍低于目标，且它本身完全不提供保形覆盖保证。
# - CQR 校准的是非对称的分位数模型，而非单一对称宽度，是四种方法中唯一达到名义覆盖目标的方法。
# - ACI 的区间在四种方法中最宽，仍未达标，因为每次更新都必须等待前瞻结果到期。
#
# 在这个例子中，宽度与覆盖率没有同步变化：最宽的区间并非最接近目标，这正是比较的意义所在。

# %% [markdown] tags=[]
# <a id="7-position-sizing-application"></a>
#
# ## 7. 应用于仓位规模设定
#
# 较宽的区间表示较大的不确定性，相应地会降低仓位。事前固定预算 `REFERENCE_INTERVAL_WIDTH` 决定缩放尺度，因此任何一折都无须使用其他时期观察到的区间宽度：
#
# $$\text{Relative Exposure} = \frac{B}{\text{Interval Width}}$$


# %% [markdown] tags=[]
# 缩放函数只依赖该折的校准区间宽度和固定预算。因此，改变另一折的数据，不会影响先前展示的敞口。


# %% tags=[]
def fixed_budget_exposure(widths: list[float], budget: float) -> np.ndarray:
    # 中文说明
    # 使用事前固定的不确定性预算对区间宽度进行缩放。
    """Scale interval widths by an ex-ante fixed uncertainty budget."""
    width_array = np.asarray(widths)
    if np.any(width_array <= 0):
        raise ValueError("Interval widths must be positive")
    return budget / width_array


# %% tags=[]
if all_metrics:
    example_metrics = list(all_metrics.values())[0]
    widths = [2 * r["half_width"] for r in example_metrics["results"]]
    position_sizes = fixed_budget_exposure(widths, REFERENCE_INTERVAL_WIDTH)

    sizing_df = pl.DataFrame(
        {
            "fold": list(range(len(widths))),
            "interval_width": [round(w, 5) for w in widths],
            "relative_exposure": [round(p, 2) for p in position_sizes],
        }
    )
else:
    sizing_df = pl.DataFrame()
sizing_df

# %% [markdown] tags=[]
# 较窄的区间（较高信心）对应较大的敞口，较宽的区间（较高不确定性）对应较小的敞口。这里的预算仅作示例，并非估算出的最优值。第 19 章将不确定性、收益预测和风险约束结合起来，构建完整的仓位规模规则。
#
# 静态分割保形的区间宽度保持不变，直到再次校准。自适应保形则可在前瞻结果到期后更新残差缓冲区，扩大或缩小后续区间，无须使用尚不可观测的标签。第 12.5 节说明如何将这个更新过程与基于 SHAP 的漂移监测结合。

# %% [markdown] tags=[]
# <a id="8-key-takeaways"></a>
#
# ## 8. 要点回顾
#
# 1. **始终核对经验覆盖率**：汇总设有隔离期的各个前向滚动验证折后，没有一个资产类别的经验覆盖率恰好等于名义目标。一个类别高于目标，其余都低于目标。金融面板数据并不严格满足可交换性条件，因此理论保证不能代替按时间顺序进行的实证检验。
#
# 2. **自适应性可能比区间宽度更重要**：在 2023 年 ETF 验证折上，只有 CQR 达到目标。由于残差状态发生了变化，ACI 虽然给出了四种方法中最宽的区间，覆盖率仍低于目标。区间更宽未必意味着覆盖得更好。
#
# 3. **封装方式应与估计器匹配**：分割保形和 ACI 都可以封装点预测模型，无须对误差分布作出假设。QR 和 CQR 则要求估计器能够学习条件分位数。
#
# 4. **风险管理**：区间宽度反映预测的不确定性，可据此确定仓位大小。区间越宽，仓位就会自动调得越小。第 19 章将保形预测区间的宽度纳入凯利仓位计算。
#
# **下一步**：参见 `08_shap_analysis`，了解如何用基于 SHAP 的漂移检测补充保形不确定性分析。有关仓位大小的确定方法，请参阅第 19 章。
