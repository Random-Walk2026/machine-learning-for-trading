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
# <a id="causal-discovery-under-a-simulator-lessons-from-the-adia-lab-challenge"></a>
#
# # 模拟器设定下的因果发现：ADIA Lab 挑战赛的启示
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t`
#
# 本笔记本以 **ADIA Lab 因果发现挑战赛**（Olivetti 等，2026）为例，借这一**警示性案例**厘清合成基准在因果发现问题上能证明什么、不能证明什么。
#
# **核心认识**：ADIA 最适合被理解为衡量**已知模拟器家族下摊销推断能力**的基准。它不足以在通常的科学意义上证明“AI 可以发现因果结构”。监督模型胜出，是因为学会了模拟器从依赖模式到标签的映射，而非因为发现了因果关系。
#
# **ADIA 能说明什么**：
# - 如果有来自同一数据生成过程的大量带标签的数据集–DAG 配对，那么在该家族的新样本上，监督方法的准确率可以高于经典因果发现方法。
#
# **ADIA 未能证明什么**：
# - 单靠观测数据就足以可靠地发现因果结构。
# - 这些模型能够迁移到存在未测混杂、非平稳性和内生抽样的真实金融数据。
#
# **学习目标**：
# - LO1：理解监督式因果发现适用的“特殊设定”。
# - LO2：认识合成基准为何可能产生误导（“方差可排序性”批评）。
# - LO3：用发现结果提出假设，不把它们当作定论。
# - LO4：将候选因果关系纳入适合金融研究的验证流程。
#
# **对应章节**：第 15 章第 15.6 节（从观测数据发现因果结构）。
#
# **前置知识**：`07_tigramite_time_series` 和 `08_neural_causal_discovery`。

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 准备工作与配置

# %% [markdown]
# **要先导入 `lightgbm`，再导入 `scikit-learn`，顺序很重要。** 两者都自带 OpenMP 运行库，整个进程会使用最先加载的版本。在 macOS ARM64 上，若先加载 scikit-learn 的 `libomp`，LightGBM 下一次多线程拟合就会在 OpenMP 挂起线程的执行路径中发生段错误，直接使内核退出，且没有调用栈。下方训练单元附近的 `import
# lightgbm` 无法补救，因为模块开头导入时优先顺序已经确定。因此在这里先建立绑定，并在下面为读者再次注明。提交前钩子会检查导入顺序。

# %%
# 中文说明
# 模拟器设定下的因果发现：ADIA Lab 挑战赛的启示。
"""Causal discovery under a simulator: lessons from the ADIA Lab Challenge."""

import lightgbm as lgb  # noqa: F401  # first, for OpenMP; see the markdown above
import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
N_DATASETS = 2000
N_SAMPLES = 1000
N_SPLITS = 5
SEED = 42
N_ESTIMATORS = 500

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="2-what-adia-actually-measures-and-what-it-doesnt"></a>
#
# ## 2. ADIA 实际衡量什么，又有哪些方面没有衡量？
#
# <a id="the-special-setting"></a>
#
# ### 特殊设定
#
# ADIA 比赛采用了一种与现实世界因果发现有根本差异的**“特殊设定”**：
#
# 1. 来自同一数据生成过程的**大量带标签的数据集–DAG 配对**。
# 2. **评分时将预测的 DAG 归结为角色分类**（围绕 X 和 Y 的 8 类角色）。
# 3. **合成数据**中没有未测混杂、测量误差或非平稳性。
#
# 这一设计将“因果发现”变成了**高维模式识别**：学习从样本层面的依赖模式到角色标签的映射。由于模拟器稳定，这一映射也稳定。
#
# <a id="why-supervised-learning-wins-here"></a>
#
# ### 监督学习为什么在这里占优？
#
# 监督模型占优有三个原因：
#
# 1. **训练标签消除了可识别性瓶颈**：学习器无须解决可识别性问题，可以利用任何稳定的统计特征。
# 2. **任务范围更窄**：对一跳邻域中的节点做角色分类，比重建整张 DAG 更容易，即使重建只要求识别出正确的马尔可夫等价类。
# 3. **混合参赛方案将经典算法的输出用作特征**：将 PC/NOTEARS 的输出作为提升树的输入，借助经典因果发现方法构造特征。
#
# <a id="the-varsortability-critique"></a>
#
# ### 对“方差可排序性”的批评
#
# Reisach 等（2021）指出，合成 DAG 基准可能被“钻空子”，因为常见的模拟方法会产生与因果顺序相关的人为痕迹。模型可能仅靠学会**模拟器特有的规律**获胜，而无须学到**可迁移的因果原理**。
#
# <a id="what-this-does-not-show"></a>
#
# ### 这些结果未能证明什么
#
# ADIA 不支持“单靠现实中的观测数据就足以可靠地发现因果结构”这一说法。以下难点都被有意排除：
#
# - 未测混杂（合成数据中不存在）。
# - 测量误差、非平稳性和状态变化。
# - 反馈环和同时性。
# - 选择效应和内生抽样。
# - 时间顺序约束和混合频率。
#
# ---
#
# <a id="3-the-8-causal-categories"></a>
#
# ## 3. 八种因果类别
#
# ADIA 挑战赛根据 DAG 中各变量与指定处理（X）及结果（Y）的关系，定义了 **8 种因果类别**：
#
# | 类别 | 描述 | 在 DAG 中的位置 |
# |----------|-------------|--------------|
# | **混杂变量** | X 与 Y 的共同原因 | X ← Z → Y |
# | **碰撞点** | X 与 Y 的共同结果 | X → Z ← Y |
# | **中介变量** | 位于因果路径上 | X → Z → Y |
# | **独立变量** | 与 X、Y 无关 | Z ⊥ (X,Y) |
# | **X 的原因** | X 的直接父节点 | Z → X |
# | **X 的结果** | X 的直接子节点（Y 除外） | X → Z (Z ≠ Y) |
# | **Y 的原因** | Y 的直接父节点（X 除外） | Z → Y (Z ≠ X) |
# | **Y 的结果** | Y 的直接子节点 | Y → Z |
#
# **难在哪里？** 仅凭观测数据区分这些类别，需要推断底层因果结构，而这正是 PC 和 NOTEARS 等传统算法难以做到的。

# %%
# 定义 8 种因果角色
CAUSAL_CATEGORIES = {
    0: "Confounder",  # X 与 Y 的共同原因
    1: "Collider",  # X 与 Y 的共同结果
    2: "Mediator",  # 位于因果路径 X → M → Y 上
    3: "Independent",  # 没有因果关系
    4: "Cause of X",  # 处理的直接原因
    5: "Consequence of X",  # 处理的直接结果（Y 除外）
    6: "Cause of Y",  # 结果的直接原因（X 除外）
    7: "Consequence of Y",  # 结果的直接后果
}

# %% [markdown]
# <a id="4-generate-synthetic-training-data-with-known-dags"></a>
#
# ## 4. 从已知 DAG 生成合成训练数据
#
# ADIA 挑战赛提供了 25,000 个训练数据集，并给出各自的真实 DAG。本例自行生成合成数据演示方法。
#
# **数据生成流程**：
# 1. 生成含 5–8 个变量、拓扑顺序随机的 DAG。
# 2. 指定处理（X）与结果（Y），强制加入比赛要求的 X → Y 边。
# 3. 为其余每个变量分配 8 种角色中的一种。
# 4. 按 DAG 生成观测数据。
# 5. 创建带标签的训练示例。


# %% [markdown]
# <a id="generate-random-dags"></a>
#
# ### 生成随机 DAG
#
# 对拓扑顺序随机置换既可确保无环，又可避免变量的列号泄露它处于上游还是下游。


# %%
def generate_random_dag(n_vars: int, edge_prob: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 生成一张随机 DAG 并返回它隐藏的拓扑顺序。
    """Generate a random DAG and return its hidden topological order."""
    order = np.random.permutation(n_vars)
    W = np.zeros((n_vars, n_vars))
    for source_pos in range(n_vars):
        for target_pos in range(source_pos + 1, n_vars):
            if np.random.random() < edge_prob:
                W[order[source_pos], order[target_pos]] = 1
    return W, order


# %% [markdown]
# <a id="classify-variable-roles"></a>
#
# ### 对变量角色分类
#
# 给定 DAG，将各变量 Z 相对于处理 X 和结果 Y 的角色归入上述 8 类之一。


# %%
def classify_variable(W: np.ndarray, x_idx: int, y_idx: int, z_idx: int) -> int:
    # 中文说明
    # 根据变量 Z 相对于处理 X 和结果 Y 的角色分类，返回 0–7 的类别编号。
    """Classify variable Z relative to treatment X and outcome Y. Returns category 0-7."""
    z_causes_x = W[z_idx, x_idx] == 1
    x_causes_z = W[x_idx, z_idx] == 1
    z_causes_y = W[z_idx, y_idx] == 1
    y_causes_z = W[y_idx, z_idx] == 1

    is_mediator = x_causes_z and z_causes_y
    is_confounder = z_causes_x and z_causes_y
    is_collider = x_causes_z and y_causes_z

    if is_confounder:
        return 0
    elif is_collider:
        return 1
    elif is_mediator:
        return 2
    elif z_causes_x and not z_causes_y:
        return 4  # 仅为 X 的原因
    elif x_causes_z and not z_causes_y and not y_causes_z:
        return 5  # X 的结果
    elif z_causes_y and not z_causes_x:
        return 6  # 仅为 Y 的原因
    elif y_causes_z:
        return 7  # Y 的结果
    else:
        return 3  # 独立变量


# %% [markdown]
# <a id="generate-data-from-dag"></a>
#
# ### 从 DAG 生成数据
#
# 按线性高斯 DAG 隐藏的拓扑顺序生成观测数据。


# %%
def generate_data_from_dag(
    W: np.ndarray,
    order: np.ndarray,
    n_samples: int = 1000,
    noise_scale: float = 1.0,
) -> np.ndarray:
    # 中文说明
    # 从线性高斯 DAG 生成观测数据。
    """Generate observational data from a linear Gaussian DAG."""
    n_vars = W.shape[0]
    W_weighted = W * np.random.uniform(0.5, 1.5, size=W.shape)

    X = np.zeros((n_samples, n_vars))
    for j in order:
        parents = np.where(W_weighted[:, j] > 0)[0]
        noise = np.random.randn(n_samples) * noise_scale
        if len(parents) == 0:
            X[:, j] = noise
        else:
            X[:, j] = X[:, parents] @ W_weighted[parents, j] + noise

    return X


# %% [markdown]
# <a id="synthetic-training-dataset-generator"></a>
#
# ### 合成训练数据集生成器
#
# 从随机 DAG 构建带有变量角色标签的数据集，用于对因果结构角色进行监督分类。


# %%
def generate_training_dataset(
    n_datasets: int = 1000,
    min_vars: int = 5,
    max_vars: int = 8,
    n_samples: int = 1000,
) -> tuple[list, list, list]:
    # 中文说明
    # 生成因果角色已知的合成训练数据。
    #
    # 返回：
    #     datasets：数据矩阵列表。
    #     labels：标签数组列表（不含 X 和 Y，其余每个变量一个标签）。
    #     metadata：(W, x_idx, y_idx) 元组列表。
    """
    Generate synthetic training data with known causal categories.

    Returns:
        datasets: List of data matrices
        labels: List of label arrays (one per variable, excluding X and Y)
        metadata: List of (W, x_idx, y_idx) tuples
    """
    datasets = []
    labels = []
    metadata = []

    for _ in range(n_datasets):
        n_vars = np.random.randint(min_vars, max_vars + 1)
        W, order = generate_random_dag(n_vars, edge_prob=0.35)
        x_pos, y_pos = sorted(np.random.choice(n_vars, size=2, replace=False))
        x_idx, y_idx = order[x_pos], order[y_pos]
        W[x_idx, y_idx] = 1
        X = generate_data_from_dag(W, order, n_samples)

        dataset_labels = []
        for z_idx in range(n_vars):
            if z_idx in (x_idx, y_idx):
                continue
            category = classify_variable(W, x_idx, y_idx, z_idx)
            dataset_labels.append((z_idx, category))

        datasets.append(X)
        labels.append(dataset_labels)
        metadata.append((W, x_idx, y_idx))

    return datasets, labels, metadata


# %%
datasets, labels, metadata = generate_training_dataset(
    n_datasets=N_DATASETS,
    min_vars=5,
    max_vars=8,
    n_samples=N_SAMPLES,
)

all_labels = [category for label_list in labels for _, category in label_list]
label_counts = np.bincount(all_labels, minlength=len(CAUSAL_CATEGORIES))

# 显示文字：已生成 `{len(datasets):,}` 个 DAG 数据集，共有 `{len(all_labels):,}` 个带标签节点
print(f"Generated {len(datasets):,} DAG datasets with {len(all_labels):,} labeled nodes")
# 显示文字：是否满足比赛固定要求 X -> Y：`{all((W[x, y] == 1 for (W, x, y) in metadata))}`
print(f"Challenge invariant X -> Y satisfied: {all(W[x, y] == 1 for W, x, y in metadata)}")

# %% [markdown]
# <a id="5-feature-engineering-statistical-signatures-of-causal-roles"></a>
#
# ## 5. 特征工程：因果角色的统计特征
#
# 成绩较好的参赛方案将人工构造的统计特征与学得的表示相结合。本例的精简替代方案使用四类特征：
#
# 1. **相关统计量**：Pearson 相关、Spearman 相关、偏相关。
# 2. **条件独立性**：条件独立性（CI）检验的 p 值、条件相关。
# 3. **回归诊断**：带方向性的回归系数和拟合统计量。
# 4. **分布形状**：方差、偏度、峰度。
#
# 特意不使用列的位置编号。由于模拟器随机化拓扑顺序，标识符不应透露变量位于上游还是下游。


# %%
def compute_partial_correlation(data: np.ndarray, i: int, j: int, conditioning_set: list) -> float:
    # 中文说明
    # 给定条件变量集合，计算变量 i 与 j 的偏相关。
    """Compute partial correlation between variables i and j given conditioning set."""
    if len(conditioning_set) == 0:
        return np.corrcoef(data[:, i], data[:, j])[0, 1]

    from sklearn.linear_model import LinearRegression

    X_cond = data[:, conditioning_set]
    resid_i = data[:, i] - LinearRegression().fit(X_cond, data[:, i]).predict(X_cond)
    resid_j = data[:, j] - LinearRegression().fit(X_cond, data[:, j]).predict(X_cond)
    return np.corrcoef(resid_i, resid_j)[0, 1]


# %% [markdown]
# <a id="conditional-independence-test-feature"></a>
#
# ### 条件独立性检验特征
#
# 对偏相关作 Fisher z 变换并检验，将结果作为 ADIA 基准分类器的一项核心人工特征。


# %%
def ci_test_pvalue(data: np.ndarray, i: int, j: int, conditioning_set: list) -> float:
    # 中文说明
    # 返回使用 Fisher z 变换检验条件独立性所得的 p 值。
    """Return the Fisher-z p-value for conditional independence."""
    n, k = len(data), len(conditioning_set)
    partial_corr = compute_partial_correlation(data, i, j, conditioning_set)

    if np.isnan(partial_corr) or abs(partial_corr) >= 1:
        return 1.0

    z = 0.5 * np.log((1 + partial_corr) / (1 - partial_corr))
    z_stat = abs(z) / (1.0 / np.sqrt(n - k - 3))
    return 2 * stats.norm.sf(z_stat)


# %% [markdown]
# <a id="core-feature-extraction"></a>
#
# ### 提取核心特征
#
# 提取相关、偏相关、条件独立性检验 p 值及回归特征。


# %%
def _extract_correlation_features(data, x_idx, y_idx, z_idx):
    # 中文说明
    # 相关、偏相关与条件独立性检验 p 值。
    """Correlations, partial correlations, and CI test p-values."""
    f = {}
    f["corr_z_x"] = np.corrcoef(data[:, z_idx], data[:, x_idx])[0, 1]
    f["corr_z_y"] = np.corrcoef(data[:, z_idx], data[:, y_idx])[0, 1]
    f["corr_x_y"] = np.corrcoef(data[:, x_idx], data[:, y_idx])[0, 1]
    f["abs_corr_z_x"] = abs(f["corr_z_x"])
    f["abs_corr_z_y"] = abs(f["corr_z_y"])

    f["partial_z_x_given_y"] = compute_partial_correlation(data, z_idx, x_idx, [y_idx])
    f["partial_z_y_given_x"] = compute_partial_correlation(data, z_idx, y_idx, [x_idx])
    f["partial_x_y_given_z"] = compute_partial_correlation(data, x_idx, y_idx, [z_idx])

    f["ci_pvalue_z_x"] = ci_test_pvalue(data, z_idx, x_idx, [])
    f["ci_pvalue_z_y"] = ci_test_pvalue(data, z_idx, y_idx, [])
    f["ci_pvalue_z_x_given_y"] = ci_test_pvalue(data, z_idx, x_idx, [y_idx])
    f["ci_pvalue_z_y_given_x"] = ci_test_pvalue(data, z_idx, y_idx, [x_idx])
    f["ci_pvalue_x_y_given_z"] = ci_test_pvalue(data, x_idx, y_idx, [z_idx])
    return f


# %% [markdown]
# <a id="regression-and-statistical-features"></a>
#
# ### 回归与统计特征
#
# 使用回归系数指示方向，另加高阶分布统计量。


# %%
def extract_features(data: np.ndarray, x_idx: int, y_idx: int, z_idx: int) -> dict:
    # 中文说明
    # 提取将变量 Z 相对于 X 与 Y 分类所需的全部特征。
    """Extract all features for classifying variable Z relative to X and Y."""
    from sklearn.linear_model import LinearRegression

    features = _extract_correlation_features(data, x_idx, y_idx, z_idx)

    # 回归系数（方向指标）
    for src, tgt, prefix in [
        (z_idx, x_idx, "z_to_x"),
        (x_idx, z_idx, "x_to_z"),
        (z_idx, y_idx, "z_to_y"),
        (y_idx, z_idx, "y_to_z"),
    ]:
        m = LinearRegression().fit(data[:, [src]], data[:, tgt])
        features[f"reg_coef_{prefix}"] = m.coef_[0]
        features[f"reg_r2_{prefix}"] = m.score(data[:, [src]], data[:, tgt])

    # 高阶统计量
    features["skew_z"] = stats.skew(data[:, z_idx])
    features["kurtosis_z"] = stats.kurtosis(data[:, z_idx])
    features["skew_x"] = stats.skew(data[:, x_idx])
    features["skew_y"] = stats.skew(data[:, y_idx])

    # 方差比
    features["var_z"] = np.var(data[:, z_idx])
    features["var_ratio_z_x"] = np.var(data[:, z_idx]) / (np.var(data[:, x_idx]) + 1e-10)
    features["var_ratio_z_y"] = np.var(data[:, z_idx]) / (np.var(data[:, y_idx]) + 1e-10)

    # Spearman 相关（基于秩）
    features["spearman_z_x"] = stats.spearmanr(data[:, z_idx], data[:, x_idx])[0]
    features["spearman_z_y"] = stats.spearmanr(data[:, z_idx], data[:, y_idx])[0]

    for key, value in features.items():
        if not np.isfinite(value):
            features[key] = 0.0
    return features


# %% [markdown]
# 将特征矩阵以 pandas 数据框形式传给 LightGBM，使拟合与预测使用相同的特征名。无论输入什么，LightGBM 的 sklearn 封装都会设置 `feature_names_in_`；对裸数组，它会编造从 `Column_0` 到 `Column_n` 的名称，之后 scikit-learn 就会在每次预测时提示传入的数组没有名称。使用真实名称，也能让返回的增益重要性带有可辨认的特征标签。

# %%
all_features = []
all_targets = []
all_dataset_ids = []

for dataset_id, (data, label_list, (W, x_idx, y_idx)) in enumerate(
    zip(datasets, labels, metadata, strict=True)
):
    for z_idx, category in label_list:
        features = extract_features(data, x_idx, y_idx, z_idx)
        all_features.append(features)
        all_targets.append(category)
        all_dataset_ids.append(dataset_id)

    if (dataset_id + 1) % 500 == 0:
        # 显示文字：已处理 `{dataset_id + 1}`／`{len(datasets)}` 个数据集
        print(f"  Processed {dataset_id + 1}/{len(datasets)} datasets")

feature_df = pl.DataFrame(all_features)
X_train = feature_df.to_pandas()  # 采用带名称的列，原因见上文
y_train = np.array(all_targets)
groups = np.array(all_dataset_ids)

# 显示文字：特征矩阵形状：`{X_train.shape}`
print(f"\nFeature matrix shape: {X_train.shape}")
# 显示文字：特征数：`{feature_df.shape[1]}`
print(f"Number of features: {feature_df.shape[1]}")

# %% [markdown]
# <a id="6-baseline-conditional-independence-heuristic"></a>
#
# ## 6. 基准：条件独立性经验规则
#
# 在官方挑战赛中，传统的约束型基准取得的平衡准确率约为五分之二。下面的精简规则并非 PC 算法，它把边际和条件独立性检验直接映射为八种角色。它在本笔记本内提供基准，与监督模型使用完全相同的模拟数据集。


# %%
def ci_heuristic_baseline(features: dict[str, float]) -> int:
    # 中文说明
    # 将条件独立性检验映射为八种因果角色之一。
    """Map conditional-independence tests to one of the eight causal roles."""
    alpha = 0.05
    p_zx = features["ci_pvalue_z_x"]
    p_zy = features["ci_pvalue_z_y"]
    p_zx_given_y = features["ci_pvalue_z_x_given_y"]
    p_zy_given_x = features["ci_pvalue_z_y_given_x"]
    p_xy_given_z = features["ci_pvalue_x_y_given_z"]

    if p_zx > alpha and p_zy > alpha:
        return 3  # 独立变量
    if p_zx < alpha and p_zy < alpha:
        if p_xy_given_z > p_zx * p_zy:
            return 0  # 混杂变量
        if p_zx_given_y > alpha and p_zy_given_x > alpha:
            return 2  # 中介变量
    if p_zx < alpha and p_zy_given_x > alpha:
        return 4  # X 的原因
    if p_zy < alpha and p_zx_given_y > alpha:
        return 6  # Y 的原因
    if p_zx < alpha:
        return 5  # X 的结果
    if p_zy < alpha:
        return 7  # Y 的结果
    return 3  # 默认类别：独立变量


# %%
baseline_predictions = [ci_heuristic_baseline(features) for features in all_features]
baseline_true_labels = all_targets

baseline_accuracy = balanced_accuracy_score(baseline_true_labels, baseline_predictions)
# 显示文字：条件独立性经验规则的平衡准确率：`{baseline_accuracy:.1%}`
print(f"CI heuristic balanced accuracy: {baseline_accuracy:.1%}")

# %% [markdown]
# <a id="7-supervised-learning-group-isolated-lightgbm"></a>
#
# ## 7. 监督学习：按组隔离训练与验证的 LightGBM
#
# 获胜方案使用监督分类器，在 25,000 个已知真值的数据集上训练。这里采用分组交叉验证，同一模拟 DAG 的所有节点始终位于同一折。LightGBM 直接使用未缩放的特征，因此不会有预处理状态跨越折边界。确定性的 CPU 训练固定了直方图布局、线程数及所有相关随机种子，在锁定的环境里重复运行就能精确复现拟合所得的模型。


# %%
import lightgbm as lgb

# %%
cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
n_estimators = N_ESTIMATORS

# %%
all_oof_preds = np.zeros(len(y_train), dtype=int)
fold_scores = []
fold_importances = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups)):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]
    assert not set(groups[train_idx]).intersection(groups[val_idx])

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.1,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        seed=SEED,
        data_random_seed=SEED,
        feature_fraction_seed=SEED,
        bagging_seed=SEED,
        drop_seed=SEED,
        extra_seed=SEED,
        objective_seed=SEED,
        device_type="cpu",
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbose=-1,
        class_weight="balanced",
    )

    model.fit(X_tr, y_tr)
    fold_predictions = model.predict(X_val)
    all_oof_preds[val_idx] = fold_predictions
    fold_acc = balanced_accuracy_score(y_val, fold_predictions)
    fold_scores.append(fold_acc)
    gain = model.booster_.feature_importance(importance_type="gain")
    fold_importances.append(gain / gain.sum())
    # 显示文字：第 `{fold + 1}` 折：平衡准确率 = `{fold_acc:.1%}`
    print(f"  Fold {fold + 1}: Balanced Accuracy = {fold_acc:.1%}")

# %%
oof_accuracy = balanced_accuracy_score(y_train, all_oof_preds)
# 显示文字：整体折外平衡准确率：`{oof_accuracy:.1%}`
print(f"\nOverall OOF Balanced Accuracy: {oof_accuracy:.1%}")
# 显示文字：各折均值 ± 标准差：`{np.mean(fold_scores):.1%}` ± `{np.std(fold_scores):.1%}`
print(f"Mean ± std across folds: {np.mean(fold_scores):.1%} ± {np.std(fold_scores):.1%}")
# 显示文字：ADIA 挑战赛在官方数据上公布的最高得分：76.70%
print("ADIA challenge, top reported score on the official data: 76.70%")

# %% [markdown]
# <a id="8-model-diagnostics"></a>
#
# ## 8. 模型诊断
#
# 各角色的准确率能显示监督式模式识别在哪些类别有帮助，又在哪里仍难以辨别观测上等价的结构。两种方法在完全相同的生成数据集上比较。

# %%
per_category_rows = []
baseline_true_arr = np.array(baseline_true_labels)
baseline_pred_arr = np.array(baseline_predictions)
for cat_idx, cat_name in CAUSAL_CATEGORIES.items():
    mask_baseline = baseline_true_arr == cat_idx
    baseline_acc = (baseline_pred_arr[mask_baseline] == cat_idx).mean()
    mask_sup = y_train == cat_idx
    sup_acc = (all_oof_preds[mask_sup] == cat_idx).mean()
    per_category_rows.append(
        {
            "Category": cat_name,
            "CI heuristic": baseline_acc,
            "Supervised": sup_acc,
            "Improvement": sup_acc - baseline_acc,
        }
    )

per_category_df = pl.DataFrame(per_category_rows)

# %% [markdown]
# <a id="fold-stable-feature-importance"></a>
#
# ### 特征重要性的跨折稳定性
#
# 拟合出的树不同，按增益衡量的特征重要性也可能不同。因此，图中报告每项特征重要性在五个训练折上的均值和标准差，而非单个全样本模型的结果。

# %%
importance_array = np.vstack(fold_importances)
importance_df = pl.DataFrame(
    {
        "Feature": feature_df.columns,
        "Mean gain share": importance_array.mean(axis=0),
        "Std gain share": importance_array.std(axis=0),
    }
).sort("Mean gain share", descending=True)

# %% [markdown]
# <a id="9-visual-evidence"></a>
#
# ## 9. 图形证据
#
# <a id="the-simulator-is-imbalanced"></a>
#
# ### 模拟器生成的类别分布不均衡
#
# 独立节点远比若干具有方向性的角色更常见，因此适合使用平衡准确率。普通准确率容易被最大的类别主导。

# %%
category_tick_labels = [
    "Confounder",
    "Collider",
    "Mediator",
    "Independent",
    "Cause of X",
    "Effect of X",
    "Cause of Y",
    "Effect of Y",
]
category_compact_labels = [
    "Conf.",
    "Coll.",
    "Med.",
    "Indep.",
    "Cause X",
    "Effect X",
    "Cause Y",
    "Effect Y",
]
category_shares = label_counts / label_counts.sum()
largest_category = int(np.argmax(category_shares))

fig = go.Figure(
    go.Bar(
        x=category_tick_labels,
        y=category_shares,
        marker_color=[
            COLORS["amber"] if i == largest_category else COLORS["blue"]
            for i in range(len(category_tick_labels))
        ],
        text=[f"{share:.1%}" for share in category_shares],
        textposition="outside",
    )
)
# 显示文字：各因果角色所占的带标签节点比例
# 显示文字：因果角色
# 显示文字：带标签节点比例
fig.update_layout(
    title="Share of labeled nodes in each causal role",
    xaxis_title="Causal role",
    yaxis_title="Share of labeled nodes",
    yaxis=dict(range=[0, max(category_shares) * 1.18], tickformat=".0%"),
    margin=dict(b=100),
    showlegend=False,
)
# 显示文字：柱状图表示带标签节点中各因果角色的占比，柱顶标明数值。占比最大的类别用琥珀色，其余用蓝色。各角色的出现频率不均衡。
show_plotly_with_alt(
    fig,
    "Bar chart of the share of labeled nodes falling in each causal role, with the share "
    "printed above every bar and the largest role drawn in amber against blue for the rest. "
    "The roles are unevenly represented.",
)

# %% [markdown]
# <a id="supervision-helps-across-roles"></a>
#
# ### 对比监督学习给不同角色带来的帮助
#
# 在相同数据集上逐个角色比较，能够看出总体提升是否广泛分布，还是主要由一个优势类别驱动。

# %%
improved_count = int((per_category_df["Improvement"] > 0).sum())
fig = go.Figure()
for method, color in [("CI heuristic", COLORS["neutral"]), ("Supervised", COLORS["blue"])]:
    fig.add_trace(
        go.Bar(
            x=category_compact_labels,
            y=per_category_df[method].to_list(),
            name=method,
            marker_color=color,
        )
    )
# 显示文字：条件独立性经验规则与监督模型在各角色上的准确率
# 显示文字：因果角色
# 显示文字：该角色的准确率
fig.update_layout(
    title="Role accuracy of the CI heuristic and the supervised model",
    xaxis_title="Causal role",
    yaxis_title="Role accuracy",
    yaxis=dict(range=[0, 1], tickformat=".0%"),
    barmode="group",
    margin=dict(b=100, t=90),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：分组柱状图为每个因果角色并排列出条件独立性经验规则与监督模型的准确率，两者共用从零到一的纵轴。图上方图例标明两种方法。经验规则在若干角色上的柱子为零或接近零，因为固定规则从不分配这些类别。
show_plotly_with_alt(
    fig,
    "Grouped bar chart with one pair of bars per causal role, the conditional-independence "
    "heuristic beside the supervised model, on a shared accuracy axis running from zero to "
    "one. A legend above the plot names the two methods. The heuristic's bar sits at or near "
    "zero on several roles, which are the ones its fixed rule never assigns.",
)

# %% [markdown]
# <a id="confusion-matrix"></a>
#
# ### 混淆矩阵
#
# 按行归一化的比率显示，即使经过监督训练，仍有哪些角色从观测上难以区分；悬停文字保留原始计数。

# %%
conf_matrix = confusion_matrix(y_train, all_oof_preds)
conf_matrix_normalized = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)

fig = go.Figure(
    data=go.Heatmap(
        z=conf_matrix_normalized,
        x=category_tick_labels,
        y=category_tick_labels,
        colorscale=[
            [0.0, COLORS["silver"]],
            [0.5, COLORS["slate"]],
            [1.0, COLORS["blue"]],
        ],
        zmin=0,
        zmax=1,
        customdata=conf_matrix,
        texttemplate="%{z:.0%}",
        hovertemplate=(
            "True: %{y}<br>Predicted: %{x}<br>Count: %{customdata}<br>Rate: %{z:.1%}<extra></extra>"
        ),
    )
)
# 显示文字：折外预测的逐行归一化混淆矩阵
# 显示文字：预测类别
# 显示文字：真实类别
fig.update_layout(
    title="Row-normalized confusion matrix of the out-of-fold predictions",
    xaxis_title="Predicted category",
    yaxis_title="True category",
    # Plotly 默认从底部开始排列热力图行，因此两轴类别次序相反，正确预测的对角线会从左下延伸到右上。
    yaxis=dict(autorange="reversed"),
    height=560,
    margin=dict(l=115, b=100, t=90, r=60),
)
# 显示文字：因果角色混淆矩阵热力图按行归一化。纵轴从上到下是真实类别，横轴按相同顺序列出预测类别，因此正确预测的对角线从左上延伸至右下。每个单元格标出占该真实类别全部节点的百分比，悬停可见原始计数；颜色越深，比率越高。
show_plotly_with_alt(
    fig,
    "Heatmap of the row-normalized confusion matrix over the causal roles, true category "
    "down the vertical axis and predicted category across the horizontal one in the same "
    "order, so the correct-prediction diagonal runs from the top left to the bottom right. "
    "Each cell prints its rate as a percentage of that true category's nodes and carries the "
    "underlying count in its hover label; darker cells are higher rates.",
)

# %% [markdown]
# <a id="feature-importance"></a>
#
# ### 特征重要性

# %%
top_features = importance_df.head(12).sort("Mean gain share")
top_feature_name = importance_df["Feature"][0].replace("_", " ")
top_feature_labels = [name.replace("_", " ") for name in top_features["Feature"]]
fig = go.Figure(
    data=go.Bar(
        x=top_features["Mean gain share"].to_list(),
        y=top_feature_labels,
        orientation="h",
        marker_color=COLORS["blue"],
        error_x=dict(
            type="data",
            array=top_features["Std gain share"].to_list(),
            color=COLORS["neutral"],
        ),
    )
)
# 显示文字：各特征贡献的 LightGBM 增益份额
# 显示文字：各折中 LightGBM 增益的占比
fig.update_layout(
    title="Share of LightGBM gain carried by each feature",
    xaxis_title="Share of LightGBM gain across folds",
    yaxis_title="Feature",
    height=500,
    xaxis=dict(tickformat=".0%"),
    margin=dict(l=165, t=90),
)
# 显示文字：水平柱状图显示 LightGBM 增益份额最大的十二个特征，份额最高者在顶部。每根柱的水平误差线给出其在交叉验证折之间的分散程度。横轴以总增益的百分比表示。排名靠前的特征相距很近，彼此的次序差距落在误差线范围内。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the twelve features carrying the largest share of LightGBM gain, "
    "largest at the top, each with a horizontal error bar giving its spread across the "
    "cross-validation folds. The axis is a percentage of total gain and the top features sit "
    "close together, so the ordering among them is within the error bars.",
)

# %% [markdown]
# <a id="method-comparison"></a>
#
# ### 方法比较
#
# 前两根柱来自本笔记本相同的简化模拟器。第三根是挑战赛冠军在官方数据上报告的成绩，仅作外部参照，并非同条件排名。

# %%
method_names = [
    "Local CI heuristic",
    "Local grouped-CV LightGBM",
    "ADIA top score (reported)",
]
method_scores = [baseline_accuracy, oof_accuracy, 0.7670]
method_colors = [COLORS["neutral"], COLORS["blue"], COLORS["amber"]]

fig = go.Figure(
    go.Bar(
        x=method_names,
        y=method_scores,
        marker_color=method_colors,
        text=[f"{score:.1%}" for score in method_scores],
        textposition="outside",
    )
)
# 显示文字：方法与基准
# 显示文字：平衡准确率
fig.update_layout(
    title=(
        "Balanced accuracy of the two local methods and the reported ADIA score"
        "<br><sup>The ADIA score is external context, not a like-for-like comparison</sup>"
    ),
    xaxis_title="Method and benchmark",
    yaxis_title="Balanced accuracy",
    yaxis=dict(range=[0, 1], tickformat=".0%"),
    showlegend=False,
)
# 显示文字：柱状图比较三项平衡准确率，柱顶均标有数值：本地条件独立性经验规则、本地使用分组交叉验证的 LightGBM，以及 ADIA 挑战赛公布的最高分。第三根柱用琥珀色，表示它来自不同的数据集；标题下方的副标题也说明这不是同条件比较。
show_plotly_with_alt(
    fig,
    "Bar chart of three balanced-accuracy scores with the value printed above each bar: the "
    "local conditional-independence heuristic, the local grouped-cross-validation LightGBM "
    "model, and the top score reported in the ADIA challenge. The third bar is drawn in amber "
    "to mark that it comes from a different dataset, and a subtitle under the title repeats "
    "that it is not a like-for-like comparison.",
)

# %% [markdown]
# <a id="10-results-reflection"></a>
#
# ## 10. 如何理解结果
#
# 本地得分是在本笔记本模拟器产生的新数据集上的折外估计，不能外推为真实市场数据上的表现。各折之间的离散程度以及最弱角色的结果体现了这个适用范围。

# %%
weakest_row = per_category_df.sort("Supervised").row(0, named=True)
# 显示文字：在分组交叉验证中，监督分类器达到 **`{oof_accuracy:.1%}` 的平衡准确率**，本地条件独立性经验规则为 **`{baseline_accuracy:.1%}`**。监督分类器最弱的角色是 **`{weakest_row['Category']}`**，准确率为 **`{weakest_row['Supervised']:.1%}`**。所有数据集都来自同一个线性高斯模拟器家族，因此这个差距衡量的是该家族内的摊销推断能力，不能估计金融时间序列上因果发现的准确率。
display(
    Markdown(
        f"""
The supervised classifier reaches **{oof_accuracy:.1%} balanced accuracy** under grouped
cross-validation, compared with **{baseline_accuracy:.1%}** for the local CI heuristic. Its weakest
role is **{weakest_row["Category"]}** at **{weakest_row["Supervised"]:.1%}**. Because every dataset
comes from the same linear-Gaussian simulator family, this gap measures amortized inference under
that family. It is not an estimate of causal-discovery accuracy on financial time series.
"""
    )
)

# %% [markdown]
# <a id="11-further-reading-and-resources"></a>
#
# ## 11. 延伸阅读与资源
#
# <a id="adia-competition-resources"></a>
#
# ### ADIA 比赛资源
# - **论文**：Olivetti 等（2026），《Can AI Learn Causal Structure?》（AI 能否学会因果结构？）。
# - **任务定义**：[CrunchDAO 比赛文档](https://docs.crunchdao.com/competitions/competitions/adia-lab-causal-discovery)。
#
# <a id="critical-reading-benchmark-limitations"></a>
#
# ### 批判性阅读：基准的局限
# - **Reisach 等（2021）**，《Beware of the Simulated DAG! Causal Discovery Benchmarks May Be Easy To Game.》（谨慎对待模拟 DAG：因果发现基准可能很容易被钻空子）。[预印本](https://arxiv.org/abs/2102.13647)
#
# <a id="classical-causal-discovery-references"></a>
#
# ### 经典因果发现文献
# - Spirtes 等（2000），*Causation, Prediction, and Search*（因果、预测与搜索；PC 算法）。
# - Zheng 等（2018），《DAGs with NO TEARS》（NOTEARS）。
# - Runge 等（2019），《Detecting and Quantifying Causal Associations》（检测与量化因果关联；PCMCI）。
#
# <a id="12-key-takeaways"></a>
#
# ## 12. 要点回顾
#
# - 分组交叉验证必须将同一模拟 DAG 中的所有节点放入同一折。
# - ADIA 任务总是含有从处理到结果的边；漏掉它会改变生成的依赖结构，使比较失效。
# - 监督式发现衡量的是在同一模拟器家族内的迁移能力，无法检验未知金融数据生成过程中的因果有效性。
# - 特征重要性揭示分类器利用了哪些捷径或统计特征，不能将之解释为变量在所生成图中的因果重要性。
# - 把发现的结构视为等待稳健性检查的假设。`10_case_study_insights` 采用这一态度分析本章各案例。
#
# 关于从观测数据进行因果发现所需的假设，见第 15 章第 15.6 节。
