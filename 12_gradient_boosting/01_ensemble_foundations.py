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
# <a id="ensemble-foundations-random-forests-vs-gradient-boosting"></a>
#
# # 集成学习基础：随机森林与梯度提升
#
# **Docker 镜像**：`ml4t`
#
# 本篇使用 Chen、Pelger 和 Zhu（2020）的公司特征数据集，比较装袋法（随机森林）与提升法（XGBoost、LightGBM、CatBoost）。面板的观测单位是股票—月份，公司特征已匿名化，并预先划定训练、验证和测试时期。下方加载代码会打印每个子集的行数与特征数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 在大型金融横截面数据上，比较随机森林（装袋法）与 XGBoost、LightGBM、CatBoost（提升法）。
# - 在按时间留出的数据上，用秩 IC 评估模型。
# - 分析不同集成方法给出的特征重要性差异。
# - 测量在本基准中随机森林与三个梯度提升库之间的 IC 差距。
#
# **对应书中章节**：§12.1 说明为什么从取平均（RF）走向逐步纠错（提升法）。本篇用实测来比较两者。
#
# **前置条件**：Chen、Pelger 和 Zhu 公司特征数据集（经 `load_firm_characteristics` 加载）。
#
# **跨章联系**：这些结果供第 14 章（潜在因子模型）与第 20 章（模型综合）在同一基准上比较不同方法。

# %%
# 中文说明
# 集成学习基础：比较装袋法和提升法预测金融收益率的表现。
"""Ensemble Foundations - benchmark bagging against boosting on financial return prediction."""

import warnings

import catboost as cb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb
from IPython.display import Markdown, display
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

from data import load_firm_characteristics
from utils.paths import display_path, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLOR_CYCLER, COLORS, show_with_alt

# 在数组上拟合且提供 eval_set 时，LightGBM 会生成并记录特征名。随后每次用没有列名的数组预测，sklearn 都会因无名称可比而警告。这里只过滤这条消息，不屏蔽整个警告类别；拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

OUTPUT_DIR = get_output_dir(12, "us_firm_characteristics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% tags=["parameters"]
SEED = 42


# %%
set_global_seeds(SEED)
# %% [markdown]
# <a id="1-load-firm-characteristics-dataset"></a>
#
# ## 1. 加载公司特征数据集
#
# Chen、Pelger 和 Zhu 的数据提供了一个清晰的基准：公司特征已匿名，时间切分预先给定。训练等阶段的边界来自数据集本身，并非在此临时选取。

# %%
train_df = load_firm_characteristics(split="train")
valid_df = load_firm_characteristics(split="valid")
test_df = load_firm_characteristics(split="test")

feature_cols = [c for c in train_df.columns if c not in ["timestamp", "ret", "split", "stock_id"]]

X_train = train_df.select(feature_cols).to_numpy()
y_train = train_df["ret"].to_numpy()
X_valid = valid_df.select(feature_cols).to_numpy()
y_valid = valid_df["ret"].to_numpy()
X_test = test_df.select(feature_cols).to_numpy()
y_test = test_df["ret"].to_numpy()


def _span(frame: pl.DataFrame) -> str:
    # 中文说明
    # 报告各子集的首末年份，使边界直接取自数据。
    """Report a split's first and last year, so the boundaries come from the data."""
    return f"{frame['timestamp'].min():%Y}-{frame['timestamp'].max():%Y}"


for _name, _frame, _X in [
    ("Train", train_df, X_train),
    ("Valid", valid_df, X_valid),
    ("Test", test_df, X_test),
]:
    # 显示文字：`{_name}`：`{len(_X):,}` 条观测，`{_span(_frame)}`
    print(f"{_name}: {len(_X):,} observations, {_span(_frame)}")
# 显示文字：特征：`{len(feature_cols)}` 个公司特征
print(f"Features: {len(feature_cols)} characteristics")

# %% [markdown]
# <a id="2-evaluation-framework"></a>
#
# ## 2. 评估框架
#
# 以 Spearman 秩 IC 为主要指标，衡量模型对横截面的排序质量，并辅以 $R^2$ 和均方误差（MSE）。


# %%
def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # 中文说明
    # 计算 IC（Spearman）、R² 和 MSE。
    """Compute IC (Spearman), R², and MSE."""
    ic, ic_pvalue = stats.spearmanr(y_true, y_pred)
    return {
        "ic": ic,
        "ic_pvalue": ic_pvalue,
        "r2": r2_score(y_true, y_pred),
        "mse": mean_squared_error(y_true, y_pred),
    }


# %% [markdown]
# <a id="3-model-comparison"></a>
#
# ## 3. 模型比较
#
# 依据 Gu、Kelly 和 Xiu（2020）关于资产定价的设置选取超参数，训练四个模型。随机森林作为装袋法基准。按照 §12.1 的论点，梯度提升模型（GBM）需要超过这个基准，才足以证明其依序训练所增加的复杂度值得。

# %%
results = []
predictions = {}

# %% [markdown]
# <a id="random-forest-the-bagging-baseline"></a>
#
# ### 随机森林：装袋法基准
#
# 随机森林对各自独立构建的树取平均，可以降低方差，却会留下系统性偏差（§12.1）。

# %%
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=100,
    max_features=0.3,
    n_jobs=-1,
    random_state=SEED,
    verbose=0,
)
rf_model.fit(X_train, y_train)

rf_metrics = {
    "valid": evaluate_model(y_valid, rf_model.predict(X_valid)),
    "test": evaluate_model(y_test, rf_model.predict(X_test)),
}
predictions["RandomForest"] = rf_model.predict(X_test)
results.append(
    {
        "model": "Random Forest",
        **{f"{s}_{k}": v for s, m in rf_metrics.items() for k, v in m.items()},
    }
)

# 显示文字：随机森林：验证 IC 为 `{rf_metrics['valid']['ic']:.4f}`，测试 IC 为 `{rf_metrics['test']['ic']:.4f}`
print(
    f"Random Forest, valid IC: {rf_metrics['valid']['ic']:.4f}, test IC: {rf_metrics['test']['ic']:.4f}"
)

# %% [markdown]
# ### XGBoost
#
# XGBoost 对叶子权重施加 L1/L2 正则化，并使用二阶梯度近似。迭代轮数由提前停止来选，当验证损失不再改善时就停止训练。

# %%
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,  # 这里只是上限，实际轮数由提前停止确定
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=100,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    early_stopping_rounds=50,
    random_state=SEED,
    verbosity=0,
)
xgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

xgb_metrics = {
    "valid": evaluate_model(y_valid, xgb_model.predict(X_valid)),
    "test": evaluate_model(y_test, xgb_model.predict(X_test)),
}
predictions["XGBoost"] = xgb_model.predict(X_test)
results.append(
    {"model": "XGBoost", **{f"{s}_{k}": v for s, m in xgb_metrics.items() for k, v in m.items()}}
)

# 显示文字：XGBoost：验证 IC 为 `{xgb_metrics['valid']['ic']:.4f}`，测试 IC 为 `{xgb_metrics['test']['ic']:.4f}`
print(
    f"XGBoost, valid IC: {xgb_metrics['valid']['ic']:.4f}, test IC: {xgb_metrics['test']['ic']:.4f}"
)
# 显示文字：提前停止于第 `{xgb_model.best_iteration}` 轮，上限 1000 轮
print(f"  Early stopping at {xgb_model.best_iteration} / 1000 rounds")

# %% [markdown]
# ### LightGBM
#
# LightGBM 采用按叶生长和直方图分箱，因此在大型数据集上速度最快。控制复杂度的首要参数是 `num_leaves`，而非 `max_depth`。

# %%
lgb_model = lgb.LGBMRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=100,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=SEED,
    verbose=-1,
)
lgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])

lgb_metrics = {
    "valid": evaluate_model(y_valid, lgb_model.predict(X_valid)),
    "test": evaluate_model(y_test, lgb_model.predict(X_test)),
}
predictions["LightGBM"] = lgb_model.predict(X_test)
results.append(
    {"model": "LightGBM", **{f"{s}_{k}": v for s, m in lgb_metrics.items() for k, v in m.items()}}
)

# 显示文字：LightGBM：验证 IC 为 `{lgb_metrics['valid']['ic']:.4f}`，测试 IC 为 `{lgb_metrics['test']['ic']:.4f}`
print(
    f"LightGBM, valid IC: {lgb_metrics['valid']['ic']:.4f}, test IC: {lgb_metrics['test']['ic']:.4f}"
)

# %% [markdown]
# ### CatBoost
#
# CatBoost 使用对称树（无视树，oblivious trees），同一深度的所有节点用同一个切分规则，因此推理可以转成按位运算。留意 API 参数差别：使用 `iterations` 而非 `n_estimators`，`depth` 而非 `max_depth`，`l2_leaf_reg` 而非 `reg_lambda`。`colsample_bylevel` 按层抽取特征，XGBoost 和 LightGBM 则按树抽取。

# %%
cb_model = cb.CatBoostRegressor(
    iterations=300,
    depth=4,
    learning_rate=0.05,
    l2_leaf_reg=3.0,
    subsample=0.8,
    colsample_bylevel=0.8,
    min_data_in_leaf=100,
    random_seed=SEED,
    verbose=False,
    train_dir=str(OUTPUT_DIR / "catboost_info"),
)
cb_model.fit(X_train, y_train, eval_set=(X_valid, y_valid), verbose=False)

cb_metrics = {
    "valid": evaluate_model(y_valid, cb_model.predict(X_valid)),
    "test": evaluate_model(y_test, cb_model.predict(X_test)),
}
predictions["CatBoost"] = cb_model.predict(X_test)
results.append(
    {"model": "CatBoost", **{f"{s}_{k}": v for s, m in cb_metrics.items() for k, v in m.items()}}
)

# 显示文字：CatBoost：验证 IC 为 `{cb_metrics['valid']['ic']:.4f}`，测试 IC 为 `{cb_metrics['test']['ic']:.4f}`
print(
    f"CatBoost, valid IC: {cb_metrics['valid']['ic']:.4f}, test IC: {cb_metrics['test']['ic']:.4f}"
)

# %% [markdown]
# <a id="4-results-comparison"></a>
#
# ## 4. 结果比较

# %%
results_df = pl.DataFrame(results).sort("test_ic", descending=True)
results_df.select("model", "valid_ic", "test_ic", "valid_r2", "test_r2")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

models = results_df["model"].to_list()
x = np.arange(len(models))

# 模型通过验证集选出，因此图中验证结果用中性色，重点突出从未用于选择的测试集结果。
valid_color, test_color = COLORS["neutral"], COLORS["blue"]

# IC 比较
# 显示文字：验证集
axes[0].bar(x - 0.15, results_df["valid_ic"].to_list(), 0.3, label="Validation", color=valid_color)
# 显示文字：测试集
axes[0].bar(x + 0.15, results_df["test_ic"].to_list(), 0.3, label="Test", color=test_color)
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, rotation=15)
# 显示文字：Spearman 秩 IC
axes[0].set_ylabel("Spearman rank IC")
# 显示文字：信息系数
axes[0].set_title("Information coefficient")
axes[0].legend()

# R² 比较
axes[1].bar(x - 0.15, results_df["valid_r2"].to_list(), 0.3, label="Validation", color=valid_color)
axes[1].bar(x + 0.15, results_df["test_r2"].to_list(), 0.3, label="Test", color=test_color)
axes[1].set_xticks(x)
axes[1].set_xticklabels(models, rotation=15)
# 显示文字：样本外 $R^2$
axes[1].set_ylabel("Out-of-sample $R^2$")
axes[1].set_title("Out-of-sample $R^2$")
axes[1].legend()

# 显示文字：各模型在验证集与测试集上的秩 IC 和样本外 $R^2$
fig.suptitle("Rank IC and out-of-sample $R^2$ by model, validation and test")
# 显示文字：两幅分组柱状图，每个模型各有一对柱。左图并列显示验证集与测试集的 Spearman 秩 IC；右图比较相同子集上的样本外 $R^2$。模型按测试 IC 排列。
show_with_alt(
    fig,
    "Two panels of grouped bars, one bar pair per model. Left: Spearman rank IC on the "
    "validation split beside the test split. Right: out-of-sample $R^2$ for the same "
    "splits. The models are ordered by test IC.",
)

# %% tags=["results"]
_rf_ic = results_df.filter(pl.col("model") == "Random Forest")["test_ic"].item()
_gbm = results_df.filter(pl.col("model") != "Random Forest")
_drop = (results_df["valid_ic"] - results_df["test_ic"]).max()
# 显示文字：- 测试 IC，从高到低：
# 显示文字：- 测试 $R^2$，从高到低：
# 显示文字：- 提升模型与随机森林之间最大的测试 IC 差距：`{_gbm['test_ic'].max() - _rf_ic:+.4f}`。三个提升模型之间的极差：`{_gbm['test_ic'].max() - _gbm['test_ic'].min():.4f}`。同一模型从验证到测试的最大降幅：`{_drop:.4f}`。
display(
    Markdown(
        "- Test IC, high to low: "
        + ", ".join(
            f"{row['model']} {row['test_ic']:.4f}"
            for row in results_df.sort("test_ic", descending=True).iter_rows(named=True)
        )
        + "\n- Test $R^2$, high to low: "
        + ", ".join(
            f"{row['model']} {row['test_r2']:.4f}"
            for row in results_df.sort("test_r2", descending=True).iter_rows(named=True)
        )
        + f"\n- Widest test-IC gap between a boosted model and the Random Forest: "
        f"{_gbm['test_ic'].max() - _rf_ic:+.4f}. Spread across the three boosted "
        f"models: {_gbm['test_ic'].max() - _gbm['test_ic'].min():.4f}. Largest "
        f"validation-to-test drop within one model: {_drop:.4f}."
    )
)

# %% [markdown]
# **如何读图。** 这些柱只来自一次时间切分，没有附置信区间。它们给出本次运行的顺序，不能据此判定哪种方法在这类数据上普遍更好。结果单元打印两项数值供对照：各模型之间的测试结果相距多远，以及同一个模型从验证期到测试期能变化多少。若后者更大，模型间排名的差距小于一个模型跨期的波动，读出的排名可能只是这种波动的表现。
#
# 两幅图的模型顺序也未必相同。秩 IC 衡量模型能否排对横截面，$R^2$ 衡量预测值与实际收益率的距离，模型可以在一个指标上更优而在另一个上更差。若某个结论只在一幅图中成立，它也只针对该图度量的目标。

# %% [markdown]
# <a id="5-feature-importance"></a>
#
# ## 5. 特征重要性
#
# 各库用自己的原生尺度报告重要性：sklearn 随机森林和 XGBoost 给出归一化的增益（总和为 1），CatBoost 用预测值变化（总和为 100），LightGBM 默认使用原始切分次数（总和等于全部切分次数）。若直接对这些向量求平均，LightGBM 的计数会主导结果，所以比较前先转换为各特征**占本库总重要性的比例**。这些原生排名计算很快，但偏向可取值较多的特征（§12.2）；更稳健的归因见 §12.5 的 SHAP 分析。

# %%
_libs = ["rf", "xgb", "lgb", "cb"]
importances = (
    pl.DataFrame(
        {
            "feature": feature_cols,
            "rf": rf_model.feature_importances_,
            "xgb": xgb_model.feature_importances_,
            "lgb": lgb_model.feature_importances_,
            "cb": cb_model.feature_importances_,
        }
    )
    .with_columns(
        # 各库分别换算为占自身重要性总和的比例，使数值尺度可比较。
        [(pl.col(c) / pl.col(c).sum()).alias(c) for c in _libs]
    )
    .with_columns(avg=(pl.col("rf") + pl.col("xgb") + pl.col("lgb") + pl.col("cb")) / 4)
)

top10 = importances.sort("avg", descending=True).head(10)

# %%
fig, ax = plt.subplots(figsize=(10, 5))

features = top10["feature"].to_list()[::-1]
y_pos = np.arange(len(features))
width = 0.2

lib_colors = COLOR_CYCLER[:4]  # 蓝、琥珀、铜、绿：四种易区分的类别色
for i, (lib, label) in enumerate([("rf", "RF"), ("xgb", "XGB"), ("lgb", "LGB"), ("cb", "Cat")]):
    vals = top10[lib].to_list()[::-1]
    ax.barh(y_pos + i * width, vals, width, label=label, color=lib_colors[i])

ax.set_yticks(y_pos + 1.5 * width)
ax.set_yticklabels(features)
# 显示文字：重要性占比（各库分别归一化为总和 1）
ax.set_xlabel("Share of total importance (each library rescaled to sum to 1)")
# 显示文字：公司特征
ax.set_ylabel("Firm characteristic")
# 显示文字：四个库中重要性占比最高的公司特征
ax.set_title("Top firm characteristics by importance share, four libraries")
ax.legend(loc="lower right")
# 显示文字：水平分组柱状图，每个公司特征一组，每个库一根柱。各柱表示该特征占对应库总重要性的比例，公司特征按四个库的平均占比排序。
show_with_alt(
    fig,
    "Grouped horizontal bars, one group per firm characteristic and one bar per "
    "library, showing each library's share of its own total importance. The "
    "characteristics are ordered by the average share across the four libraries.",
)

# %% tags=["results"]
_shares = {
    label: importances.select(pl.col(lib).sort(descending=True))[lib]
    for lib, label in [("rf", "RF"), ("xgb", "XGB"), ("lgb", "LGB"), ("cb", "Cat")]
}
_largest = {label: float(share[0]) for label, share in _shares.items()}
_top_five = {label: float(share.head(5).sum()) for label, share in _shares.items()}
# 显示文字：- 单个最重要特征占各库自身总重要性的比例：
# 显示文字：- 各库前五个特征合计占比：
display(
    Markdown(
        "- Share of a library's own importance carried by its single largest "
        "characteristic: "
        + ", ".join(f"{label} {value:.0%}" for label, value in _largest.items())
        + "\n- Share carried by its top five: "
        + ", ".join(f"{label} {value:.0%}" for label, value in _top_five.items())
    )
)

# %% [markdown]
# **如何读图。** 此图提出两个问题，只能回答其中一类。各库的重要性有多集中、集中在哪些特征上，都能直接观察；两个库的分歧究竟来自数据还是度量方法，却无法判断。各库采用不纯度减少、增益、切分频率或预测值变化等不同定义。换算成占比能把数值放到同一尺度，不能让指标定义变成一样。因此某特征在一个库中排第一、在另一个库中只排中游，并未说明它真正的预测作用。
#
# §12.2 解释为什么原生排名本来就不稳定：增益偏向候选切分较多的特征，切分次数偏向连续特征；在能彼此替代的相关特征中，换一个随机种子就可能改变名次。这也是 §12.5 改用 SHAP 归因的理由，其定义对每种模型都相同。

# %% [markdown]
# <a id="6-save-outputs"></a>
#
# ## 6. 保存输出

# %%
test_dates = test_df["timestamp"].to_list()

# 每个模型先生成一个数据帧，再将它们拼接。
pred_frames = []
for model_name, preds in predictions.items():
    pred_frames.append(
        pl.DataFrame(
            {
                "timestamp": test_dates,
                "y_true": y_test.astype(np.float64),
                "y_pred": np.asarray(preds, dtype=np.float64),
                "model": model_name,
            }
        )
    )

predictions_df = pl.concat(pred_frames)
predictions_df.write_parquet(OUTPUT_DIR / "gbm_predictions.parquet")

results_df.write_csv(OUTPUT_DIR / "gbm_results.csv")
importances.write_parquet(OUTPUT_DIR / "gbm_feature_importances.parquet")

# 显示文字：已将 `{len(predictions_df):,}` 条预测、结果摘要和特征重要性保存至 `{display_path(OUTPUT_DIR)}`
print(
    f"Saved {len(predictions_df):,} predictions, results summary, and feature importances to {display_path(OUTPUT_DIR)}"
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **提升模型与装袋基准的差距，小于从验证集到测试集的降幅。** 上面的结果单元打印了两项数值。一次切分且没有区间估计，测得如此小的差距，只能说明本次结果。它是 §12.1 所述原理可能预期的证据形态，但并不构成对该原理的检验。
#
# 2. **秩 IC 与 $R^2$ 对相同模型的排序可能不同。** 前者衡量横截面预测的次序，后者衡量预测与实际收益率的距离。选择哪个指标取决于下游策略如何使用预测，应在比较之前决定，不能看完结果再选。
#
# 3. **提前停止让数据选择复杂度，无需猜测。** XGBoost 远在轮数上限之前就已停止，具体轮数见输出。对这种信号很弱的目标，这决定了迭代轮数究竟发挥正则化作用，还是成为又一个要由研究者拍板的超参数。
#
# 4. **各库的原生重要性即使重新缩放，排名也无法直接横比。** 这里的比例之所以能共享坐标轴，是因为分别除以各自的总和，不代表四种库衡量同一件事。§12.5 的 SHAP 归因才提供对每种模型都一致的定义。
#
# **接下来**：第 14 章在同一基准上拟合潜在因子模型（IPCA、RP-PCA、CAE、SDF-GAN）。正因为使用同一基准，各章的方法才可对照。
