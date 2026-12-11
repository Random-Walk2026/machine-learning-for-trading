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
# <a id="firm-characteristics-what-the-latent-factor-family-is-and-who-publishes-what"></a>
#
# # 公司特征：潜在因子模型族及各笔记本的发布分工
#
# 此前三本笔记本均直接从特征预测收益。潜在因子模型族则假设横截面由少数共同因子驱动，把特征视为**公司对这些因子的暴露程度**的证据。要估计的是特征到暴露的映射，它在所有公司和月份间共享，因此使用整个面板拟合。
#
# 这里的因子指多家公司共同随之变动的收益序列。“潜在”表示它无法直接观测，面板没有任何一列就是该因子；因子与暴露一起估计，不是先测量因子再回归。于是公司当月收益等于其暴露乘以当月因子收益，再加上剩余部分。
#
# **少数因子驱动横截面是一项可能出错的假设。** 若少数因子驱动 2,500 家公司，横截面中彼此独立的结构就远少于其宽度所暗示的数量；正是这项限制将参数数目控制在该面板能够估计的范围内。若限制有误，收益主要来自残差，整个族都会落后于未施加这种约束的直接预测器。应与线性模型、提升树和表格模型族比较来判断，故这些族在 [`10_model_analysis`](10_model_analysis.ipynb) 汇合。
#
# 因此每个模型成员都预先声明因子数。下面四本笔记本各自在拟合前给出自己的设定。
#
# 这里声明四个成员，可将它们理解为**两对模型**：
#
# | 笔记本 | 模型 | 采用的假设 |
# |---|---|---|
# | [`08a_ipca`](08a_ipca.ipynb) | 工具变量 PCA | 暴露是特征的**线性**函数 |
# | [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) | 条件自编码器 | 保留相同结构，但映射采用**神经网络** |
# | [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) | 随机折现因子 | 取消两阶段拆分，直接为横截面定价 |
# | [`08d_supervised_autoencoder`](08d_supervised_autoencoder.ipynb) | 监督自编码器 | 取消两阶段拆分，只保留瓶颈，直接预测收益 |
#
# 第一对仅在一个函数的形状上不同，适合彼此对照。第二对从相反方向取消两阶段结构，一个直接定价，另一个直接预测。特别是 `08d`，构成本族自身的对照：保留低维瓶颈，却放弃因子解释；与结构模型之间的表现差距有助判断该结构的价值。
#
# **普通 PCA 有意未列入。** 它寻找收益面板中解释方差最多的方向，不使用特征，且要求能在整个样本中识别同一家公司。本次发布的匿名标识仅在各张量区块内部有效，不能满足后一条件。因此 `config/training/{label}.yaml` 没有声明 `pca`，改由 IPCA 担任基于特征排序的线性基准。
#
# **学习目标**
#
# - 指出这个模型族比直接预测器多作了哪些假设。
# - 将分散在各笔记本中的成员理解为一个已声明模型族的全体候选。
# - 检查现有笔记本是否覆盖已声明菜单。
#
# **书中对应内容：** 第 14 章第 14.5 至 14.7 节（高级条件因子模型、
# 条件自编码器，以及随机折现因子和监督自编码器）。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb) 和
# [`04_evaluation`](04_evaluation.ipynb).
#
# **写入内容：** 无。本笔记本不拟合模型，也不打开留出期。它指向的四本笔记本
# 分别发布自己的候选集合，[`10_model_analysis`](10_model_analysis.ipynb) 将它们与其他模型族比较。

# %%
# 中文说明
# 美国公司特征潜在因子模型族的索引与覆盖性检查。
"""Index and coverage check for the US firm characteristics latent-factor family."""

import ast
from pathlib import Path

import polars as pl

from case_studies.research import declared_labels, load_model_configs, open_study
from utils.paths import REPO_ROOT

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-the-declared-menu"></a>
#
# ## 1. 已声明的菜单
#
# `config/training/{label}.yaml` 列出各标签对应的模型族成员，每个已声明标签都指定相同的四个。四本执行笔记本合起来负责发布所有这些候选。

# %%
declared_labels(study, "latent_factors")

# %%
menu = load_model_configs(study, "latent_factors")
menu

# %% [markdown]
# <a id="2-which-notebook-claims-which-member"></a>
#
# ## 2. 各笔记本负责哪个成员
#
# 菜单只规定必须产生哪些模型。这个族拆成四本笔记本，每本按自己的候选集合名称发布一个模型，所以映射关系由实际笔记本定义，在此读取。
#
# **若菜单声明了某个成员却没有笔记本认领，它就不会发布，而且其他检查发现不了。** 各执行笔记本只将自己覆盖的标签与自己的声明行比较，无法看见任何笔记本都没有请求的模型，因此需要本单元格。
#
# 下面的 `NOTEBOOK_DIR` 是仓库所在位置。`get_case_study_dir` 用于回答本案例的数据在哪里读写，`ML4T_OUTPUT_DIR` 会使它指向隔离目录。这对标签、特征和运行日志是正确的；但笔记本属于源代码，仍在源码目录。若在重定向目录用 glob 匹配，找不到任何笔记本，就会误报所有成员都未被认领。

# %%
NOTEBOOK_DIR = REPO_ROOT / "case_studies" / "us_firm_characteristics"


def claimed_model(path: Path) -> str:
    # 中文说明
    # 返回指定潜在因子执行笔记本实际发布的模型。
    #
    # 从笔记本自身绑定的 `MODEL_NAME` 读取。若在这里维护清单，就会重复声明同一事实，即使笔记本改变，清单和它自己依然一致，恰恰掩盖本单元格要检查的问题。
    """Return the model a latent-factor execution notebook publishes.

    Read from the notebook's own `MODEL_NAME` binding rather than from a list kept here. A list
    would be a second declaration of the same fact, and the failure it invites is the one this
    cell exists to detect: it would keep agreeing with itself after a notebook changed.
    """
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MODEL_NAME" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{path.name} binds no MODEL_NAME")


notebooks = sorted(NOTEBOOK_DIR.glob("08[a-z]_*.py"))
if not notebooks:
    raise RuntimeError(f"no latent-factor execution notebooks under {NOTEBOOK_DIR}")
claims = pl.DataFrame(
    {
        "notebook": [path.stem for path in notebooks],
        "config_name": [claimed_model(path) for path in notebooks],
    }
).sort("config_name")
claims

# %%
declared_models = set(menu.get_column("config_name"))
claimed = claims.get_column("config_name").to_list()
if len(claimed) != len(set(claimed)):
    raise RuntimeError(f"two notebooks claim the same latent-factor model: {sorted(claimed)}")
if set(claimed) != declared_models:
    raise RuntimeError(
        "the latent-factor notebooks do not cover the declared menu; "
        f"unclaimed {sorted(declared_models - set(claimed))}, "
        f"undeclared {sorted(set(claimed) - declared_models)}"
    )
# 显示文字：已声明 `{len(declared_models)}` 个成员，每个都恰好由一本笔记本认领
print(f"{len(declared_models)} declared members, each claimed by exactly one notebook")

# %% [markdown]
# <a id="3-what-each-one-costs-to-publish"></a>
#
# ## 3. 发布各成员的成本
#
# 一个成员贡献的预测集数量等于标签数乘以检查点数。检查点来自具体的训练方式：IPCA 以交替最小二乘拟合至收敛，每折一个状态；两个自编码器在声明的训练预算内按预设间隔保存；随机折现因子分阶段训练，在所声明的累计轮次清单上保存。各本笔记本都在拟合前用计划表显示自己的数量。
#
# 因此全族不能共用一个候选集合。集合是不可变的预测标识清单，而四个成员分别在不同时间由四本笔记本拟合。如果共用一个名称，最先运行者要么挡住其他成员，要么只能发布缺少其余成员的快照。

# %%
labels = declared_labels(study, "latent_factors")
pl.DataFrame(
    {
        "config_name": sorted(declared_models),
        "labels": [len(labels)] * len(declared_models),
        "population": [
            f"us_firm_characteristics-{name}-validation-v1" for name in sorted(declared_models)
        ],
    }
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 值得注意什么
#
# **一个模型族拆成多本笔记本后，需要统一核对覆盖范围。** 每本可以判断自己是否拟合了所有已声明标签，却看不出菜单中是否还有第五个成员无人负责。第 2 节直接读取各本源码中的声明，因此只扩充菜单而未增加对应笔记本会报错，新笔记本重复发布其他笔记本的模型也会报错。
#
# **这四个成员并非逐级递进。** 有意义的比较包括第一对的线性映射与网络映射、第二对的定价与预测，还有跨组的 `08b` 与 `08d`：后二者共用相同网络与瓶颈，只有是否施加因子结构不同。只给四者统一排个名，会掩盖这些问题。
#
# **本笔记本有意不比较运行结果。** [`10_model_analysis`](10_model_analysis.ipynb) 才会在候选完整、选择规则明确时，将四套集合彼此比较，并与线性、提升树、表格模型族比较。在这里提前比较只会覆盖部分候选，而且 [`09_causal_dml`](09_causal_dml.ipynb) 尚未运行。

# %% [markdown]
# **下一步：** [`08a_ipca`](08a_ipca.ipynb) 发布线性成员，宜先读它，
# 因为随后的三个成员均通过各自对这一基准所作的改变来说明。
