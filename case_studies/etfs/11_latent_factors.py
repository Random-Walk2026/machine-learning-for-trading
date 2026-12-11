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
# <a id="etfs-what-the-latent-factor-family-is-and-who-publishes-what"></a>
#
# # ETF：潜在因子模型做什么，各份笔记本分别发布什么
#
# 前面三份建模笔记本都直接用一行特征预测收益率。[`06_linear`](06_linear.ipynb)为每个特征列估计一个系数，[`07_gbm`](07_gbm.ipynb)用特征值作为分裂依据，[`08_tabular_dl`](08_tabular_dl.ipynb)通过隐藏层组合特征。三者的区别在于可以拟合什么形式的函数。
#
# 潜在因子模型从另一个问题出发。它假设这 100 只基金沿着少数几个共同方向波动，将特征视为衡量**一只基金对各共同方向有多大暴露**的依据。模型要估计的是从特征到因子暴露的映射。所有基金、所有日期共用这个映射，因此需要在整个面板上拟合，而不是每次只拟合一个截面。
#
# 这里声明了五个成员。理解它们的方式是**一个基准，加上两组各有两个成员的对照**，不宜把五者排成同一条由低到高的序列。
#
# | 笔记本 | 模型 | 模型假设或做法 |
# |---|---|---|
# | [`11a_pca`](11a_pca.ipynb) | 主成分分析 | 只使用收益率面板，不读取特征 |
# | [`11b_ipca`](11b_ipca.ipynb) | 工具变量主成分分析 | 因子暴露是特征的**线性**函数 |
# | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | 条件自编码器 | 沿用相同结构，以**神经网络**表示映射 |
# | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | 随机贴现因子 | 省去两阶段拆分，直接进行截面定价 |
# | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | 监督式自编码器 | 省去两阶段拆分，直接预测收益率，只保留低维瓶颈层 |
#
# `11a`提供的是比较基准。它不以任何特征为条件，因此其余四种条件模型超过它的部分，可以衡量引入条件信息所带来的改进。如[`11a_pca`](11a_pca.ipynb)所述，本案例之所以能用这个基准，是因为同一只 ETF 从样本开头到结尾都对应同一只基金。如果面板成员不断进入和退出，就无法按这种方式估计，运行器也会拒绝执行。
#
# 第一组的两个成员只有一个函数的形式不同，因此适合对照阅读。第二组的两个成员从不同方向打破了两阶段结构：一个直接定价，一个直接预测。`11e`是其中唯一完全不依赖这一模型族核心假设来拟合的成员：它保留低维瓶颈层，同时舍去因子解释。它与`11c`所用的网络也不同，因此二者并不构成控制其他条件不变的对照。
#
# **学习目标**
#
# - 说清潜在因子模型比直接预测模型多作了什么假设。
# - 将分散在不同笔记本中的同族成员作为一个共同声明的候选范围来阅读。
# - 检查现有笔记本是否覆盖了训练菜单声明的所有成员。
# - 说明为什么五个成员可以共享菜单，却无法共同发布同一个候选集合。
#
# **书中位置**：第 14 章第 14.5 至 14.7 节讨论连接经济学与统计学的方法、条件自编码器、随机贴现因子和监督式自编码器。第 13 章第 13.3 节介绍对收益率面板进行的主成分分析，其结果由`11a`发布。
#
# **先修内容**：特征矩阵见[`03_financial_features`](03_financial_features.ipynb)和[`04_model_based_features`](04_model_based_features.ipynb)；滚动前推验证的分折方式见[`05_evaluation`](05_evaluation.ipynb)。
#
# **写入的内容**：无。本笔记本不拟合模型，不登记运行，也不打开留出集。它指向的五份笔记本都在研究阶段的边界内运行，各自发布自己的候选集合。第 3 节将直接从它们的源码读取发布情况。等到[`13_model_analysis`](13_model_analysis.ipynb)，才把这些结果与其他模型族进行比较。

# %%
# 中文说明
# ETF 潜在因子模型族的索引与覆盖范围检查。
"""Index and coverage check for the ETF latent-factor family."""

import ast
import re
from pathlib import Path

import polars as pl
import yaml

from case_studies.research import declared_labels, load_model_configs, open_study
from utils.paths import REPO_ROOT

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-the-declared-menu"></a>
#
# ## 1. 训练菜单声明了哪些成员
#
# `config/training/{label}.yaml`按标签列出本模型族的成员，每个已声明的标签都有相同的五个成员。这五份执行笔记本共同负责覆盖这份清单。

# %%
declared_labels(study, "latent_factors")

# %%
menu = load_model_configs(study, "latent_factors")
menu

# %% [markdown]
# <a id="2-which-notebook-claims-which-member"></a>
#
# ## 2. 哪个成员由哪份笔记本负责
#
# 菜单说明必须产出哪些结果，但不指定由谁产出。这个模型族分布在五份笔记本中，每份都在自己的候选集合名称下发布一个模型。因此，成员与笔记本之间的对应关系已经写在笔记本里，本节直接读取这些声明。
#
# **如果菜单里声明了一个成员，却没有任何笔记本负责它，就不会发布它的任何结果，其他地方也查不出这个遗漏。** 这是因为各执行笔记本都只把自身覆盖的标签与自己声明的行进行核对，看不到一个连运行请求都没有的模型。这个单元就是用来发现这种空缺的。

# %%
# 这里使用仓库的路径。辅助函数 `get_case_study_dir` 回答的是“这个案例从哪里读取数据、又把数据写到哪里”。`ML4T_OUTPUT_DIR` 可以把这些读写重定向到独立的根目录，适用于标签、特征和运行日志。这里查找的笔记本属于源文件，位于源码目录；如果沿用重定向路径，下方的文件名匹配会一个都找不到，进而把每一个已声明的成员误报为无人负责。
NOTEBOOK_DIR = REPO_ROOT / "case_studies" / "etfs"


def claimed_model(path: Path) -> str:
    # 中文说明
    # 返回一份潜在因子执行笔记本所发布的模型。
    #
    # 直接读取笔记本内部的 `MODEL_NAME` 赋值。如果在这里另存一份列表，就相当于对同一事实作了第二次声明：即使笔记本发生改变，这份清单与自身核对仍然一致。这个单元的目的恰好是发现这种偏差。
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


notebooks = sorted(NOTEBOOK_DIR.glob("11[a-z]_*.py"))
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
# 显示文字：共有 `{len(declared_models)}` 个已声明成员，每个成员都恰好由一份笔记本负责。
print(f"{len(declared_models)} declared members, each claimed by exactly one notebook")

# %% [markdown]
# <a id="3-what-each-one-costs-to-publish"></a>
#
# ## 3. 发布每个成员的结果需要多少工作
#
# 每个成员贡献的预测集数量等于其标签数乘以检查点数。检查点由估计器的训练方式决定，各成员并没有统一的设置。PCA 和 IPCA 直接求解至完成，每折只保留一个状态。两种自编码器都按声明的训练轮数预算训练，并按约定间隔保存状态。随机贴现因子模型分阶段训练，在预先列出的累计训练轮次上保存状态。
#
# 下方直接从各估计器自己的配置中读取保存计划。每份笔记本解析后的执行计划都有一个`checkpoints`列，它根据这些字段推导，并会在开始拟合之前打印出来；应以这一列的计数为准。

# %%
CONFIG_DIR = REPO_ROOT / "case_studies" / "config"
SCHEDULE_KEYS = ("n_epochs", "checkpoint_interval", "checkpoint_epochs")


def declared_schedule(name: str) -> str:
    # 中文说明
    # 概括估计器配置声明的检查点保存计划。
    """Summarise the checkpoint schedule an estimator's configuration declares."""
    config = yaml.safe_load((CONFIG_DIR / name / f"{name}.yaml").read_text())
    declared = {key: config[key] for key in SCHEDULE_KEYS if key in config}
    return ", ".join(f"{key}={value}" for key, value in declared.items()) or "none declared"


labels = declared_labels(study, "latent_factors")
notebook_for = dict(zip(claims.get_column("config_name"), claims.get_column("notebook")))


def publishes_population(tree: ast.Module) -> bool:
    # 中文说明
    # 判断一份笔记本是否调用 `run_model_population`，从而判断它是否会发布一个候选集合。
    #
    # 这里遍历解析后的源码，原因与上面的 `claimed_model` 采用语法解析一样：这五份笔记本中有四份在“运行自己的配置”这段已注释的示例中写有该调用。仅在文本中查找子串，就可能把从未真正执行该调用的笔记本也判为会发布。若简单匹配今天恰巧分对，也仅仅是因为当前恰好有一份笔记本没有那条注释。
    """Whether a notebook calls `run_model_population`, and so publishes a population.

    Walked out of the parsed source for the same reason `claimed_model` above parses rather than
    pattern-matches: four of these five notebooks carry the call inside the commented "Running
    configurations of your own" block, so a substring test over the text answers yes for a
    notebook that never executes it. That the classification is right today is an accident of
    which notebook happens to lack that comment.
    """
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_model_population"
        for node in ast.walk(tree)
    )


def published_population(source: str, tree: ast.Module, name: str) -> str:
    # 中文说明
    # 从成员自己的笔记本中读取并返回它发布的候选集合名称。
    #
    # 若在这里直接拼出 `etfs-{name}-validation-v1`，每个声明的成员都会得到一个集合名，即便它的笔记本实际上没有发布任何集合。读者便会拿着这个名字去登记表中查找，结果一无所获。因此，这里从实际产生默认名称的赋值语句读取它。
    """Return the population name a member's notebook publishes, read from that notebook.

    Assembling `etfs-{name}-validation-v1` here would name a population for every declared member,
    including one whose notebook publishes none - a name the reader would look for in the registry
    and not find. The default is read from the assignment that produces it instead.
    """
    if not publishes_population(tree):
        return "none - publishes no population"
    default = re.search(r'population_name = POPULATION_NAME or f"([^"]+)"', source)
    if default is None:
        raise ValueError(f"{notebook_for[name]}.py publishes a population under no readable name")
    return default.group(1).replace("{MODEL_NAME}", name)


def label_coverage(tree: ast.Module) -> str:
    # 中文说明
    # 统计成员对应的笔记本会拟合多少个已声明标签。
    #
    # 迁移到新流程的笔记本会解析已声明的菜单，如果缺少自己声明的某个标签便会抛出异常，所以它会拟合全部声明标签。没有发布候选集合的笔记本则使用另一种运行器，只接收一个主标签，并限制可运行的变体数量。这时就不能把菜单中的标签总数填进来，结果会用文字说明它实际采用的方式。当前没有成员走这条路径，但这里仍保留这个分支，因为分类来自源码，而非本页预设。
    """How many of the declared labels the member's notebook fits.

    A migrated notebook resolves the declared menu and raises if a label it declared is missing, so
    it fits all of them. A notebook that publishes no population is on a runner that takes one
    primary label and a variant cap instead, so the count is not the menu's and is reported as
    what it is rather than as a number. No member is on that path today; the branch stays because
    the classification is read from the sources rather than declared here.
    """
    return str(len(labels)) if publishes_population(tree) else "primary only"


members = sorted(declared_models)
sources = {name: (NOTEBOOK_DIR / f"{notebook_for[name]}.py").read_text() for name in members}
trees = {name: ast.parse(source) for name, source in sources.items()}
pl.DataFrame(
    {
        "config_name": members,
        "labels": [label_coverage(trees[name]) for name in members],
        "schedule declared": [declared_schedule(name) for name in members],
        "population": [published_population(sources[name], trees[name], name) for name in members],
    }
)

# %% [markdown]
# 这解释了为什么整个模型族无法共同发布一个候选集合。一个集合是一份不可变的预测标识清单，而五个成员由五份笔记本在不同时间拟合。若共用一个名称，最先运行的笔记本要么挡住另外四份，要么只能发布一个缺少其余成员的快照。

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 阅读时值得留意什么
#
# **一个模型族分散在多份笔记本中，就需要有一处检查整体覆盖范围；本页承担这项工作。** 每一份执行笔记本都能确认自己是否拟合了声明的所有标签，但没有任何一份能发现菜单里多出的第六个成员根本没有对应的笔记本。第 2 节直接从各笔记本的源码读取它负责哪个成员。如果只向菜单添加模型却未补充相应的笔记本，检查会失败；新增的笔记本如果与另一份重复负责同一模型，检查也会失败。
#
# **五个成员没有天然的总排名。** 它们由一个基准和两组对照构成。第一组适合比较线性映射与神经网络映射；第二组适合比较直接定价与直接预测。此外，每个成员都可以和不以任何特征为条件的`11a`比较。硬把五者排成一列，会遮住这些差别。
#
# **`11c`与`11e`看上去像第三组对照，实际上无法用它们单独检验因子结构的作用。** 二者确实都用神经网络，其中一个施加因子结构，另一个没有。但是它们的深度、宽度、正则化和学习率也都不同，结果之差不能归因于因子结构本身。特别说明这一点，是为了避免把它们误读为控制了其他因素的实验。
#
# **本页有意将结果比较留到后面。** 五个候选集合之间的比较，以及与线性模型、提升模型和表格模型的比较，都交由[`13_model_analysis`](13_model_analysis.ipynb)处理。届时可以看到完整的候选范围，也有明确的筛选规则。如果现在就比较，[`12_causal_dml`](12_causal_dml.ipynb)还没有运行。按验证期回测夏普比率做筛选，是在[`14_backtest`](14_backtest.ipynb)中完成的，不能依据之前展示的任何排名提前决定。

# %% [markdown]
# **下一步**：先读[`11a_pca`](11a_pca.ipynb)，它发布无条件基准。后面四种方法的介绍都从它们在这一基准上增加了什么讲起。
