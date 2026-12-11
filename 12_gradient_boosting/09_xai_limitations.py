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
# <a id="xai-limitations-explanation-instability"></a>
#
# # 可解释人工智能的局限：解释可能不稳定
#
# **第 12 章，第 12.5 节**：用 SHAP 解释模型
#
# <a id="purpose"></a>
#
# ## 本笔记本的用途
# 在依据 SHAP 作出特征筛选、风险分配或报告披露等后续决策之前，需要先了解模型解释有哪些局限。本笔记本通过示例说明这些局限。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 识别解释的不稳定性：预测值相近，SHAP 贡献分布却可能不同
# - 用梯度提升模型（GBM）与随机森林演示跨模型类别的罗生门效应
# - 理解在什么情况下 SHAP 归因反映的是某个模型特有的拟合方式，而非数据本身的真实规律
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **第 12.5 节**：罗生门效应，同一个预测可以有多种解释
# - **相关笔记本**：`08_shap_analysis`（SHAP 基础）、`11_conformal_gbm`（不确定性量化）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 可解释人工智能的局限：改变随机种子或模型类别后，解释可能不再稳定。
"""XAI Limitations - explanation instability across seeds and model families."""

import warnings

# 先加载 lightgbm，再加载任何会引入 scikit-learn 的模块，其中包括 ml4t.diagnostic。进程会采用最先加载的 OpenMP 运行时，在 macOS ARM64 上搞错加载顺序会导致段错误。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series

# LightGBM 用数组拟合并传入 eval_set 时会生成特征名；随后，每次用数组调用 predict 时，因为数组没有可供比对的特征名，sklearn 都会发出警告。这里只过滤这一条消息，同类的其他警告仍会显示。拟合和预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

import shap
from sklearn.ensemble import RandomForestRegressor

from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLOR_CYCLER, show_with_alt

# %% tags=["parameters"]
# 将注释放在赋值语句上方，因为参数行的注释中如果含有 `=`，papermill 就会丢弃整行。
MAX_SYMBOLS = 0  # 全部标的
SEED = 42


# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="2-load-data"></a>
#
# ## 2. 加载数据

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d", max_symbols=MAX_SYMBOLS)
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

# 使用滚动前推验证的第一折
split = mds.splits[0]
train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values

# 去掉标签为 NaN 的样本
train_valid = np.isfinite(y_train)
test_valid = np.isfinite(y_test)
X_train, y_train = X_train[train_valid], y_train[train_valid]
X_test, y_test = X_test[test_valid], y_test[test_valid]

# 保留测试集的日期和证券代码，以计算横截面 IC
test_entity_col = mds.entity_cols[0]
dates_test = df.loc[test_mask, date_col].values[test_valid]
symbols_test = df.loc[test_mask, test_entity_col].values[test_valid]


def cross_sectional_ic_mean(y_true, y_pred, dates, symbols):
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# 显示文字：ETF：训练集 `{len(X_train):,}` 条，测试集 `{len(X_test):,}` 条（`{len(FEATURE_COLS)}` 个特征）
print(f"ETFs: {len(X_train):,} train / {len(X_test):,} test ({len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="3-demonstration-1-similar-predictions-different-explanations"></a>
#
# ## 3. 演示 1：预测相似，解释却不同
#
# 两个样本的预测值即使几乎相同，各特征的 SHAP 贡献也可能截然不同。换言之，模型可以通过不同的特征贡献组合得出相同答案。

# %%
model = lgb.LGBMRegressor(n_estimators=100, max_depth=4, random_state=SEED, verbose=-1)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
predictions = model.predict(X_test)

# %%
# 寻找预测值相近而 SHAP 贡献差异较大的样本对
n_samples = min(500, len(predictions))
prediction_diffs = np.abs(predictions[:n_samples, None] - predictions[None, :n_samples])
shap_diffs = np.sqrt(
    ((shap_values[:n_samples, None, :] - shap_values[None, :n_samples, :]) ** 2).sum(axis=2)
)

# 采用较宽松的筛选条件：预测差异位于最低的 25%，SHAP 差异位于最高的 75%
pred_threshold = np.percentile(prediction_diffs[prediction_diffs > 0], 25)
shap_threshold = np.percentile(shap_diffs[shap_diffs > 0], 75)

mask = (prediction_diffs < pred_threshold) & (shap_diffs > shap_threshold) & (prediction_diffs > 0)
pairs = np.argwhere(mask)

# %%
# 显示文字：共搜索 `{n_samples}` 个样本，找到 `{len(pairs)}` 对解释不稳定的样本
print(f"Searched {n_samples} samples: {len(pairs)} instability pairs found")
# 显示文字：预测差异阈值：`{pred_threshold:.6f}`
print(f"  Prediction threshold: {pred_threshold:.6f}")
# 显示文字：SHAP 距离阈值：`{shap_threshold:.4f}`
print(f"  SHAP distance threshold: {shap_threshold:.4f}")

if len(pairs) > 0:
    i, j = pairs[0]
    instability_df = pl.DataFrame(
        {
            "feature": FEATURE_COLS,
            f"SHAP (sample {i})": shap_values[i].round(4),
            f"SHAP (sample {j})": shap_values[j].round(4),
            "abs_diff": np.abs(shap_values[i] - shap_values[j]).round(4),
        }
    ).sort("abs_diff", descending=True)

    # 显示文字：示例：样本 `{i}` 和 `{j}`
    print(f"\nExample: samples {i} and {j}")
    # 显示文字：预测差异：`{abs(predictions[i] - predictions[j]):.6f}`
    print(f"  Prediction diff: {abs(predictions[i] - predictions[j]):.6f}")
    # 显示文字：SHAP 贡献向量的欧氏距离：`{shap_diffs[i, j]:.4f}`
    print(f"  SHAP Euclidean distance: {shap_diffs[i, j]:.4f}")
else:
    instability_df = pl.DataFrame(
        schema={
            "feature": str,
            "SHAP (sample a)": float,
            "SHAP (sample b)": float,
            "abs_diff": float,
        }
    )
    # 显示文字：没有样本对同时满足两个阈值。预测结果与 SHAP 贡献紧密相关，
    print("\nNo pairs met both thresholds; predictions and SHAP are tightly coupled")
    # 显示文字：这是在本数据集上观察到的结果。它说明，对于这组 ETF 特征，
    print("in this dataset. This is informative: it means the model's explanation")
    # 显示文字：模型给出的解释相对稳定。
    print("space is relatively stable for the ETF feature set.")
instability_df.head(10)

# %% [markdown]
# **解读**：SHAP 给出的解释并不唯一。不同的特征贡献组合可以产生相同的预测。找到不稳定样本对时，即使两个预测值只相差不到一个百分点，SHAP 贡献最大的三个特征也可能完全不同。模型投入生产后，报告特征重要性时应给出置信区间，而不能只给点估计。

# %% [markdown]
# <a id="4-demonstration-2-rashomon-effect-across-model-families"></a>
#
# ## 4. 演示 2：不同模型类别之间的罗生门效应
#
# 预测能力相近的模型，可能将预测归因于不同特征。这里用三个不同的随机种子各训练一个 LightGBM 模型，再与一个随机森林比较，观察不同架构给出的解释如何分歧。

# %%
# 训练包含随机成分，换用随机种子就会得到不同的模型。
_lgb_kw = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    verbose=-1,
)
model_configs = [
    ("LightGBM (seed=42)", lgb.LGBMRegressor(**_lgb_kw, random_state=42)),
    ("LightGBM (seed=123)", lgb.LGBMRegressor(**_lgb_kw, random_state=123)),
    ("LightGBM (seed=456)", lgb.LGBMRegressor(**_lgb_kw, random_state=456)),
    (
        "RandomForest",
        RandomForestRegressor(n_estimators=200, max_depth=6, random_state=SEED, n_jobs=-1),
    ),
]

# %%
model_results = []
importance_arrays = []

for name, m in model_configs:
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)

    exp = shap.TreeExplainer(m)
    sv = exp.shap_values(X_test)
    mean_abs = np.abs(sv).mean(axis=0)

    model_results.append({"model": name, "ic": round(ic, 4)})
    importance_arrays.append(mean_abs)

# %%
rashomon_df = pl.DataFrame(model_results)
rashomon_df

# %% [markdown]
# 阅读表格时应看各结果之间的跨度。三个 LightGBM 模型只有随机种子不同。它们的验证集 IC 所覆盖的范围，比其中任一模型与随机森林之间的差距都大，随机森林的结果也落在这个范围内。在本例中，更换随机种子对验证集 IC 的影响大于更换模型类别。无论改变的是种子还是架构，都可以看到罗生门效应：预测表现相近，归因到的特征却不同。

# %%
# 列出每个模型排名前 5 的特征
for i, (name, _) in enumerate(model_configs):
    order = np.argsort(importance_arrays[i])[::-1][:5]
    top5 = [(FEATURE_COLS[idx], round(importance_arrays[i][idx], 4)) for idx in order]
    print(f"{name}: {', '.join(f'{f} ({v})' for f, v in top5)}")

# %%
# 用分组条形图比较各模型的 SHAP 重要性分布
fig, ax = plt.subplots(figsize=(12, 5))
n_feat = min(10, len(FEATURE_COLS))
top_feats_idx = np.argsort(importance_arrays[0])[::-1][:n_feat]
feat_names = [FEATURE_COLS[idx] for idx in top_feats_idx]

x = np.arange(n_feat)
width = 0.2
colors = COLOR_CYCLER[:4]  # 用四种不同的颜色区分类别（蓝色、琥珀色、铜色、绿色）

for i, (name, _) in enumerate(model_configs):
    vals = [importance_arrays[i][idx] for idx in top_feats_idx]
    ax.bar(x + i * width, vals, width, label=name, color=colors[i])

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(feat_names, rotation=45, ha="right", fontsize=9)
# 显示文字：|SHAP| 的均值
ax.set_ylabel("Mean |SHAP|")
# 显示文字：不同随机种子与模型类别下，各特征的 SHAP 绝对值均值
ax.set_title("Mean absolute SHAP by feature, across seeds and model families")
ax.legend(fontsize=8)
# 显示文字：每组条形对应一个特征，每根条形对应一个模型。条长表示 SHAP 绝对值的均值，用于对比三个随机种子的 LightGBM 与一个随机森林。
show_with_alt(
    fig,
    "Grouped bars of mean absolute SHAP value, one group per feature and one bar per "
    "model, comparing three LightGBM seeds against a Random Forest.",
)

# %% [markdown]
# **解读**：若一个特征在四个模型中（包括 GBM 和随机森林）都名列前茅，它更有可能反映数据的真实结构。只在一个模型类别中突出的特征，则可能反映该架构特有的拟合方式。若后续决策要依据 SHAP 归因，就应使用不同模型设定交叉验证归因结果。

# %% [markdown]
# <a id="5-stakeholder-guidance"></a>
#
# ## 5. 如何面向不同读者解释模型
#
# | 读者 | 建议采用的解释形式 | 需要说明的局限 |
# |----------|------------------------|------------|
# | 风险经理 | SHAP 汇总图 | 相关 $\neq$ 因果 |
# | 交易员 | 特征重要性排名 | 重新训练后排名可能改变 |
# | 监管机构 | 模型文档 | 应列出置信区间 |
# | 量化研究员 | 完整的 SHAP 分析及特征交互效应 | 检验更换随机种子后结果是否稳定 |

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 要点回顾
#
# 1. **解释不稳定**：预测值接近的样本，SHAP 贡献最大的特征可能不同。同一个输出可以由不同的特征贡献组合产生。
#
# 2. **罗生门效应**：架构或随机种子不同的模型会把预测归因于不同特征。SHAP 解释反映的是模型各自的拟合方式，不能据此断定数据的真实规律。
#
# 3. **实践建议**：报告特征重要性的置信区间，检验结果在不同随机种子和模型架构下的稳定性，切勿声称 SHAP 可以证明因果关系。
#
# **下一步**：SHAP 的基础用法和漂移检测见笔记本 `08_shap_analysis`；相关理论框架见本章第 12.5 节。
