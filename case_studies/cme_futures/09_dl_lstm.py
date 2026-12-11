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
# <a id="cme-futures-sequence-models"></a>
#
# # CME 期货：序列模型
#
# 本笔记本评估已声明的 NLinear 和 LSTM 序列模型配置。每个输入窗口只包含一个品种的观测值，且在对应的预测时间戳之前结束。清洗间隔和交叉验证折的边界防止序列跨入另一个验证区间，隐藏状态也不会在品种之间或不同折之间传递。
#
# 每个已声明的训练轮次检查点都会发布，同时附上拟合得到的权重，并明确按时间顺序可用于预测的确切范围。MC dropout 并非未声明的附带实验。配置选择仍由 `13_backtest` 中的验证集回测决定。
#
# 前置笔记本：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="what-a-sequence-model-reads-that-the-other-families-do-not"></a>
#
# ## 序列模型能读到哪些其他模型族读不到的信息
#
# 此前，每个模型族在每个决策时点看到的都是每个品种的一行数据，即描述该品种当时状况的特征向量。若要反映品种如何达到当前状态，就必须把这段历程加工成特征列，例如 21 个交易日的波动率、综合动量指标，或根据滚动窗口计算的持有收益 z 分数。模型看到的只是汇总结果，从未看到路径本身。
#
# 序列模型读取的正是这条路径。它的输入是一个窗口，包含某一品种的连续观测值，其架构专门利用这些观测值的先后顺序。这里要检验的观点是，近期走势的形态包含任何一组固定的汇总统计量都未能捕捉的信息。一个品种的持有收益稳步升至当前水平，另一个品种的持有收益则冲高后回落，即使两者最终数值相同，21 个交易日的波动率也相同，它们仍有区别。
#
# 对于这三十个期货品种，窗口也是本案例中最稀缺的数据。以特征行为输入的模型每天可以从每个品种获得一个训练样本，而序列模型的每个样本都需要一整个窗口。因此，同一段历史能提供的独立样本更少，而且各窗口彼此高度重叠。与拥有数百万条序列的基准测试相比，我们有理由预期这些模型在本案例中会更难取得好表现。无论回测结果如何，解读时都值得把这一数据结构上的原因考虑在内。
#
# <a id="two-architectures-and-why-both"></a>
#
# ### 两种架构，以及为何两者都要评估
#
# **LSTM** 逐个时间步处理窗口，将隐藏状态传递到下一步，并学习保留哪些信息、遗忘哪些信息。它是一种通用方法，但通用性也有代价：参数多，训练慢，面对短而嘈杂的序列时，模型也完全有能力把训练数据记下来。
#
# **NLinear** 的做法几乎相反。它用线性映射将输入窗口转换为预测值，并加入一个归一化步骤：映射前先减去窗口的最后一个值，映射后再将其加回。减去末值就是这一方法的核心：模型由此预测序列相对于当前水平的*变化量*，而非水平本身，从而消除原本会主导朴素拟合的漂移。
#
# 这里纳入 NLinear，是因为近期多项研究经过仔细评估后发现，在许多预测基准测试中，简单的线性基线模型能够达到甚至超过复杂序列架构的表现。这一发现在反复检验后依然成立，值得据此设计实验。把两种架构都跑一遍，本案例就能实际检验“复杂模型应该胜出”这一说法，而无需将其视为前提。
#
# <a id="where-a-sequence-model-can-leak-and-what-stops-it"></a>
#
# ## 序列模型可能在哪里发生信息泄漏，又如何防止
#
# 窗口覆盖一段时间，而非单个时点，因此比其他模型族多了几处可能发生信息泄漏的环节。
#
# - **每个窗口都在其预测时间戳之前结束。** 窗口中的最后一个观测值严格早于待预测时点，因此预测时绝不会读到要预测的那根 K 线。
# - **清洗间隔和折边界防止窗口跨入另一个区间。** 如果没有这些限制，结束位置刚过折边界的窗口就会向前延伸到边界另一侧，用于预测验证集各行数据的窗口也就会与训练期重叠。从输出中看不出这个问题：预测日期正确，收益率也是真实的。
# - **隐藏状态不会在品种之间或不同折之间传递。** LSTM 的状态会不断积累它见过的信息，因此将状态带过边界，也就把信息带过了边界。与特征列不同，隐藏状态从不出现在任何数据框中，下游环节也就无从察觉这种泄漏。
#
# 这三项措施各有独立的作用机制，并非把同一项保证重复三遍。因此，每项措施都要单独落实，不能只对输出做一次检查。

# %%
# 中文说明
# 拟合已声明的 CME 期货序列模型集合。
"""Fit the declared CME futures sequence-model population."""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    model_request_catalog,
    open_study,
    product_universe_table,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_catalog,
    run_resolved_model_requests,
)
from case_studies.research import SUPERSEDES_LIVE, population_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 本次运行要替换的模型集合。`"live"` 指运行开始时生效的那一代，不会因某次运行发布了新一代而过时。如果尚无此名称的模型集合，例如刚检出代码时，就没有可指定的替换对象，本次运行会写入第一代。
SUPERSEDES_POPULATION: str | None = SUPERSEDES_LIVE
# 用于拟合的设备。留空表示使用该模型集合发布时所用的设备。
DEVICE: str = ""
# 本次运行将结果发布到的模型集合。留空表示发布到正式集合，在其他设备上运行时不允许这样做。
POPULATION_NAME: str = ""

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 已声明的请求
#
# 每行请求都标明架构、标签和发布的配置。序列长度、检查点设置、随机种子、间隔策略和设备共同决定请求解析后的计算标识。
#
# **设备在这里显式声明，而非通过继承获得。** 如果不显式指定设备，共享序列适配器就会使用写在 `case_studies/utils/deep_learning.py` 中的默认字面值 `"cuda"`。若 CUDA 不可用，解析请求时就会抛出 `CUDA was requested for sequence training, but CUDA is unavailable`，而不会悄然将拟合转移到 CPU。由于请求在解析时就被拒绝，此时拟合尚未开始。在请求中写明设备，读者看到请求就能知道这一要求，无需深入两层实现去查找。无论是否显式指定该设备，解析后的规格哈希值都相同，因此这里只是写明了已发布的运行实际使用的设备。
#
# 设备本身就是决定模型拟合结果的因素，而非附注：在 GPU 和 CPU 上训练同一架构时，累加求和的顺序不同，最终得到的权重也不同。`PUBLISHED_DEVICE` 是拟合该模型集合所用的设备，正式集合只接受这一设备。没有 NVIDIA 显卡的读者可设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，用相同的配置网格拟合出一个独立的模型集合，回测不会读取该集合。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r}, which is not the {PUBLISHED_DEVICE!r} this "
        f"population was published on, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

population_name = POPULATION_NAME or "cme_futures-deep_learning-validation-v1"

study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog("deep_learning", labels=ALL_LABELS)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
universe = product_universe_table()
universe

# %%
resolved_model_plan(resolved)

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行与验证
#
# 共享序列适配器负责构建窗口、重新加载检查点、检查预测覆盖范围以及重启运行。即使某个配置运行失败，它也不能自行从模型集合快照中消失。
#
# **关键在于“不能自行消失”。** 编写配置遍历程序时，很自然的做法是捕获并记录错误，然后用成功的配置继续运行。这样得到的集合取决于哪些配置碰巧训练成功，而非事先声明了哪些配置。排行榜看起来仍然合理，训练失败的配置与从未请求过的配置也无从区分。与其他模型族相比，序列模型更容易出现这种情况，因为它们可能耗尽内存，也可能在数据稀少的品种上无法收敛。
#
# <a id="what-mc-dropout-is-and-why-it-is-declared-rather-than-switched-on"></a>
#
# ### 什么是 MC dropout，为何要事先声明，而不能临时启用
#
# 训练时，dropout 会随机停用部分单元，使网络无法依赖任何一条特定路径。**MC dropout** 在预测时仍保持启用，并执行多次前向传播。每次结果略有不同，这些结果的离散程度可以用来估计模型对该次预测的不确定性。
#
# 这个量很有用，例如，按不确定性的倒数确定仓位大小的配置器就需要它。但这种做法也改变了模型的输出。对多次随机前向传播取平均得到的预测值，与确定性预测值并不相同；如果某次运行悄然启用 MC dropout，就会以同一配置名称发布不同的数值。因此，是否启用 MC dropout 属于事先声明的配置，并计入配置标识。这就是开头所说的“并非未声明的附带实验”：只有模型集合明确标注为 MC dropout 预测，这些预测才属于此类，任何一次运行都不能自行决定。
#
# <a id="why-checkpoints-are-published-rather-than-chosen"></a>
#
# ### 为何发布各个检查点，而不预先从中挑选
#
# 与 `08_tabular_dl` 中一样，神经网络的拟合是一条训练轨迹。如果先根据验证表现挑出最佳训练轮次，再报告该模型的验证表现，报告的数值本身就包含了筛选的影响。每个已声明的检查点都单列为一行候选项，再由 `13_backtest` 根据夏普比率从中选择。这样，检查点的选择与其他候选项经过同一套筛选流程，也一并计入试验总数。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name=population_name,
        resolved_requests=resolved,
        supersedes=population_supersedes(
            study,
            name=population_name,
            declared=SUPERSEDES_POPULATION,
        ),
    )
else:
    if WORKSPACE is None or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, resolved)
    population = None

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "training_hash",
    "prediction_hash",
).sort("label", "config_name", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("sequence execution returned a partial prediction")
catalog
