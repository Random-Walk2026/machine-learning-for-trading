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
# <a id="cme-futures-tabular-deep-learning"></a>
#
# # CME 期货：表格深度学习
#
# TabM 采用参数利用率高的神经网络集成，使用与线性模型和梯度提升模型相同的特征行，每行只包含当时可获得的信息。预先声明的各项配置采用不同的模型容量，沿用 `05_evaluation` 的滚动前推分折方案和标签约定。
#
# 共享运行器发布每个预先声明的训练轮次检查点，同时发布其拟合权重和确切的验证覆盖范围。`13_backtest` 中的等权重验证回测评估所有检查点，并按夏普比率进行选择。
#
# 前置步骤：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="why-a-neural-network-on-a-feature-table-at-all"></a>
#
# ## 为什么要在特征表上使用神经网络
#
# 深度学习凭借在图像、音频和文本上的表现赢得了声誉。这些输入具有网络可以利用的结构：相邻像素彼此相关，词语有先后顺序，网络架构也依照这些结构设计。由人工构造的特征组成的表格并不具备这样的结构。任意调整列的顺序都不会改变含义，既没有可供卷积利用的局部结构，也没有可供循环网络遍历的序列。
#
# 对于这类输入，梯度提升树仍是有待超越的基准。它们经常胜过神经网络，因此“表格深度学习”仍是一个活跃的研究领域，尚无定论。树模型无需预处理就能处理尺度各异的特征，几乎无需付出代价就能忽略无关列，还能按阈值划分样本。特征表中的许多实际关系恰好如此：当某个变量高于某一水平时，效应就会出现，低于这一水平时则不会出现。
#
# 因此，本阶段从一个具体问题出发，不预设答案：在这份面板数据上，使用这些特征，神经网络能否发现 `07_gbm` 中的树模型未能发现的规律？它按相同的分折和标签约定，读取相同的、只含当时可用信息的特征行，从而在比较中单独考察模型族的影响。
#
# <a id="what-tabm-is-doing-differently"></a>
#
# ### TabM 的做法有何不同
#
# 提高神经网络可靠性的一种直观做法是训练多个网络，再对它们的预测取平均，从而降低由初始化和优化器所走路径带来的方差。代价也很明显：k 个模型需要 k 倍的计算量和 k 倍的内存。
#
# TabM 是一种参数利用率高的集成方法：训练出的模型在行为上相当于多个模型，但各成员共享大部分权重，因此只需接近单个模型的成本就能对预测取平均。这一点在这里比在大型数据集上更重要，因为对这种规模的面板而言，最容易出问题的是方差而非偏差。在小而嘈杂的特征表上，单个网络从不同起点出发，可能得到截然不同的拟合结果，结果之间的差距甚至可能超过所要衡量的交易优势。
#
# 预先声明的配置中，`varies model capacity` 也出于同一考虑。调整模型容量，就是在拟合训练样本和泛化到样本之外之间权衡。在噪声较大的面板上，最佳容量通常比直觉所认为的小得多。预先声明多种容量，再交由回测选择，就不必凭猜测决定。
#
# 与 `07_gbm` 比较时，有一点值得说明：神经网络需要对特征进行标准化，树模型则不需要。因此，两个模型族虽然读取相同的列，实际输入却不完全相同。结果的差异有一部分来自预处理，并非完全来自模型族。这一点无法避免，因为用尺度各异且未经标准化的特征训练网络，训练无法正常进行。在把两者的差距完全归因于模型的表达能力之前，应当考虑到这一点。
#
# <a id="why-every-checkpoint-is-published"></a>
#
# ### 为什么发布每个检查点
#
# 神经网络的拟合过程是一条经过一系列状态的轨迹，并非只产生一个模型。选择保留哪个状态，与选择网络架构同样重要。运行器发布每个预先声明的训练轮次检查点，以及各自的拟合权重和验证覆盖范围。`13_backtest` 对待这些检查点与对待其他配置一样，按夏普比率进行选择。
#
# 把检查点全部发布出来，比预先挑出一个更如实地反映了选择过程。如果先根据验证表现选出最佳训练轮次，再报告该模型的验证表现，那么报告的数值本身就已经包含了选择效应。即使由人工挑选而非通过搜索选出，这一点也不会改变。预先声明检查点，就能让这项选择与其他选择经过相同的筛选流程，计入同一个试验总数。下游计算折减夏普比率时还要除以这个数，因此增加试验次数是有代价的。

# %%
# 中文说明
# 拟合预先声明的 CME 期货 TabM 模型集合。
"""Fit the declared CME futures TabM population."""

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
from case_studies.research import SUPERSEDES_LIVE, supersedes_for_run

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 表明本次运行旨在延续以此模型集合名称发布的版本序列。
# `SUPERSEDES_LIVE` 无需显式给出哈希值就能表达这一意图：如果重新运行时集合成员发生变化，
# 却未指定要取代的版本，注册表就会拒绝此次运行；而显式给出的哈希值必须与注册表中
# 每次发布都会更新的值相等。`supersedes_for_run` 根据注册表解析出该值，
# 并在传入该值会被拒绝的情况下将其省略，包括读者刚克隆的干净副本、调用方自定义的
# `POPULATION_NAME` 以及预览运行。
SUPERSEDES_POPULATION: str | None = SUPERSEDES_LIVE
# 用于拟合的设备。留空表示使用发布此模型集合时所用的设备。
DEVICE: str = ""
# 本次运行要将结果发布到的模型集合。留空表示发布正式集合，
# 在其他设备上运行时不允许这样做。
POPULATION_NAME: str = ""

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 预先声明的请求
#
# 配置中的两个收益预测期限都列在同一张可查看的请求表中。预览时，如需限制训练轮数或折数，必须通过 `PREVIEW_REDUCTIONS` 传入限制。这样会改变运行标识，并将输出排除在正式目录之外。
#
# 把缩减设置纳入运行标识，而非仅用标志位记录，可以避免日后把缩减运行误认为正式运行。预览即使只训练了两轮，没有完成预先声明的训练计划，也会产生真实的预测集和指标。单看这些数值，看不出它们只用了原定工作量的一部分。由于缩减设置参与哈希计算，缩减运行的记录不会与正式记录具有相同的标识，查询时也就不会替代正式记录返回，而且回测读取的目录会将其排除。
#
# 另一种做法是用布尔值标明“这是一次预览”。但只要有人查询注册表时没有检查这个值，这种做法就会失效，导致排行榜悄然出错，表面上却看不出异常。
#
# **TabM 在 GPU 上运行，请求中明确指定了设备，而非沿用默认设置。** 如果没有显式指定，共享适配器就会使用 `case_studies/utils/tabular_dl.py` 中写定的字面值 `"cuda"`，而 `resolve_torch_device` 会抛出 `CUDA was requested but is unavailable`，不会悄悄转到 CPU 上拟合。在请求中写明设备，读者查看请求时就能看到这项要求。无论是否显式指定该设备，解析后的规格哈希值都相同，因此这里只是明示了已发布运行的实际做法。
#
# 同一个网络分别在 GPU 和 CPU 上训练时，求和的累加顺序不同，得到的权重也不同。因此，设备也是决定拟合结果的因素，会计入这次计算的标识，而非仅作为附带信息记录。`PUBLISHED_DEVICE` 表示拟合此模型集合时所用的设备，正式集合只接受该设备。没有 NVIDIA 显卡的读者可设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，按相同的配置网格拟合模型，形成自己的集合。回测读取的目录会排除该集合的记录。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r}, which is not the {PUBLISHED_DEVICE!r} this "
        f"population was published on, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

population_name = POPULATION_NAME or "cme_futures-tabular_dl-validation-v1"

study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog("tabular_dl", labels=ALL_LABELS)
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
# 共享 TabM 适配器负责确保预处理在各折内进行、训练使用指定的随机种子、拟合状态得到持久化，并确保检查点的归属和预测结果的纳入资格符合约定。
#
# **上述环节中，最容易出错的是折内预处理。** 神经网络的输入需要标准化，也就是先减去均值，再除以尺度参数，两者都需要估计。如果在整个面板上估计这两个量，再将它们用于各折，就会造成数据泄漏：训练样本在中心化时使用的均值已经反映了验证期的信息，由此生成的预测也就利用了模型本不该看到的数据的汇总信息。这种泄漏很小，也很隐蔽。无论对预测数据框做什么断言检查，都发现不了它，因为泄漏的信息是两个从未出现在输出中的数值。因此，适配器会在每一折的训练数据上重新拟合标准化器。
#
# **固定随机种子，才能让训练结果可以复现，而不只是一次随机抽样的结果。** 同一配置使用不同种子运行两次，会得到不同的拟合结果。在这种规模的面板上，两次结果的差距可能与回测试图衡量的差异相当。固定种子并不会改善模型，但它让指标数值可以归因于配置，而非一次随机抽样，这正是比较不同配置的前提。
#
# 这也是为什么要将种子纳入解析后的规格，而非仅将其设为笔记本中的常量。如果种子只传给训练调用，就成了一个改动后不会改变运行标识的参数：一旦更改种子，注册表仍会返回用旧种子拟合的结果，笔记本却会声称用的是新种子。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name=population_name,
        resolved_requests=resolved,
        supersedes=supersedes_for_run(
            study,
            population_name=population_name,
            declared=SUPERSEDES_POPULATION,
            execution_tier=EXECUTION_TIER,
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
    raise RuntimeError("TabM execution returned a partial prediction")
catalog
