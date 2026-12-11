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
# <a id="us-equities-panel-finding-the-few-things-three-thousand-stocks-have-in-common"></a>
#
# # 美国股票面板：寻找三千只股票共有的少数驱动因素
#
# 此前的所有模型都用每只股票自身的特征预测它的收益。但股票并不独立波动：在广泛的股票面板上，任意一天的大部分变动都与影响所有股票的一个共同变化有关；还有少数其他变化，会分别影响成员彼此重叠的若干组股票。**潜在因子**就是这种共同变动，它是从收益如何一起变化中提取出的模式，而非某人提前算好的一列数据。每只股票都有自己的**载荷**，表示它受该模式影响的程度。
#
# 本案例拟合两种提取因子的方法，理解两者的区别正是本节的核心：
#
# - [`13a_pca`](13a_pca.ipynb) 只从收益面板提取因子。主成分分析要找到能解释最多共同波动的股票组合，整个过程无需事先知道股票的其他属性。每只股票的载荷是在训练窗口中拟合出来的一个数，随后沿用。
# - [`13b_ipca`](13b_ipca.ipynb) 让载荷取决于股票*具有什么特征*。工具变量主成分分析把股票载荷写成其可观测特征的函数；两只具有相同特征的股票获得相同载荷，同一只股票的特征改变时，其载荷也随之改变。
#
# **为什么需要第二种方法？** 直接为个股估计的载荷无法用于未见过的股票，也无法随公司本身的变化而调整。对于股票不断进出、公司规模与价值在十年间不断变化的面板，这是一项实质性局限。把载荷与特征关联能够克服该限制，代价是作出更强的假设：特征与载荷之间的关系长期稳定，而且对所有股票都相同。
#
# **本笔记本不运行模型。** 它是两本执行笔记本的索引：列明名称，打开其发布的结果，并确认两者均已完成。哪一种更有预测价值属于另一个问题，由 [`15_model_analysis`](15_model_analysis.ipynb) 回答。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 从收益面板本身出发，而非用某个算法的定义，解释潜在因子与载荷。
# - 说明直接附于个股的载荷与取决于股票特征的载荷有何不同，并举出只有后者能处理的情形。
# - 说明条件化载荷额外依赖什么假设，以及何时应对该假设有所怀疑。
# - 解读已发布的潜在因子结果表，并识别完整与不完整的结果。
#
# **书中对应内容**：第 13 章。
#
# **前置条件**：[`13a_pca`](13a_pca.ipynb) 和 [`13b_ipca`](13b_ipca.ipynb) 已发布
# 本索引要读取的结果。
#
# **写入内容**：无，仅进行读取。

# %%
# 中文说明
# 潜在因子模型执行笔记本的参考索引。
"""Reference index for the latent-factor execution notebooks."""

import os
from pathlib import Path

import polars as pl

from case_studies.research import Study, open_study

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE = "experiments"

# %% [markdown]
# <a id="what-the-two-notebooks-published"></a>
#
# ## 两本笔记本发布了什么
#
# 每个标签与每种因子模型的组合各占一行。读表时检查两点。
#
# **每个标签下都应有两种模型的记录。** 如果某个标签下有 PCA 行却没有 IPCA 行，说明第二本笔记本未在该标签上运行完毕。此时，[`15_model_analysis`](15_model_analysis.ipynb) 的比较衡量的就是标签之间的差异，无法据此判断因子模型之间的差异。
#
# **参与比较的各行应具有相同的 `cv_identity`。** 它记录每项结果在拟合和评分时采用的向前滚动设计。两行的该值不同，说明它们使用了不同的评估窗口，给这两行排序无法形成有效比较。
#
# 正式运行读取已发布的案例，预览运行读取独立工作区。

# %%
if EXECUTION_TIER == "canonical":
    # 不传工作区参数地调用 `Study.open` 即可只读打开已发布案例，适合本笔记本无需写入的用途。这里不用 `open_study`；`open_study` 会以重新生成结果的方式打开案例。
    study = Study.open(CASE_STUDY_ID)
elif EXECUTION_TIER == "preview":
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

latent_results = (
    study.predictions.table(include_preview=EXECUTION_TIER == "preview")
    .filter(
        (pl.col("family") == "latent_factors")
        & (pl.col("split") == "validation")
        & (pl.col("execution_tier") == EXECUTION_TIER)
        & pl.col("complete")
    )
    .select(
        "label",
        "config_name",
        "checkpoint_kind",
        "checkpoint_value",
        "cv_identity",
        "training_hash",
        "prediction_hash",
    )
    .sort("label", "config_name", "checkpoint_kind", "checkpoint_value")
)
# 本笔记本只为 `13a_pca` 和 `13b_ipca` 登记的结果建立索引，自身不计算任何新值，所以必须在它们之后运行。流程没有其他机制强制这一顺序：筛选不到记录时只会返回空数据框，不会报错，而该数据框又是笔记本的唯一结果。于是唯一结果为空白的渲染，看上去与顺利运行无异。完全为空和下文预期的部分缺失须分别处理：“上方缺少某行时，运行生成它的笔记本”以仍有一些记录为前提；如果一行都没有，就意味着还没有拟合过任何潜在因子模型。
if latent_results.is_empty():
    raise ValueError(
        "no latent_factors predictions are registered for this execution tier: run "
        "13a_pca and 13b_ipca first. This notebook only indexes what they publish."
    )
latent_results

# %% [markdown]
# <a id="what-happens-next"></a>
#
# ## 后续步骤
#
# 如果上方缺少某一行，请运行负责生成该行的笔记本。执行笔记本会复用已存在的结果标识，不会从头重拟合，因此重新运行开销小且安全。
#
# [`15_model_analysis`](15_model_analysis.ipynb) 把这些结果与其他模型族一起读取，比较谁能更好地给横截面排序。[`16_backtest`](16_backtest.ipynb) 会对每个结果进行回测。本索引不作筛选，本案例也没有调优因子数量：各模型预设分别声明一个数量，如果要扫描不同因子数，就属于另一个实验。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **两个模型用不同的信息回答同一个问题。** PCA 只观察收益如何共同变动，IPCA 还获得各股票的特征。假设特征与载荷之间的关系能够跨股票、跨时期成立，两者之间的表现差异就反映了特征在这个面板中带来的价值。
#
# **因子模型压缩信息，压缩必有取舍。** 用少数因子概括三千只股票的面板，意味着单只股票独有的内容按构造就不会进入预测。这是有意作出的取舍。要使用个股特有信息，可以回看本案例此前的模型。
#
# **已知局限。** 因子数来自声明，并未经过搜索，因此这里只能看到给定数量产生的结果，无法确认它是否合适。两个模型都只在训练窗口中拟合，但当案例推进到此处时，用于评分的验证折已经被反复查看。潜在因子本身也没有名字，它只是收益空间中的一个方向；给这个方向赋予经济叙事，超出了本笔记本能支持的解释。
