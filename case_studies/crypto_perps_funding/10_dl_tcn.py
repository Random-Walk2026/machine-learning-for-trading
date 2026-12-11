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
# <a id="a-third-way-to-read-the-same-window"></a>
#
# # 读取同一窗口的第三种方式
#
# [`09_dl_lstm`](09_dl_lstm.ipynb) 比较了两种读取同一个 60 期结算窗口的方式：
# NLinear 用一次线性映射处理整个窗口，LSTM 则逐个结算时点读取窗口，
# 并在各时点之间传递状态。本笔记本加入第三种方式，按完全相同的请求约定拟合模型，
# 使比较中的唯一区别就是模型架构。
#
# **时间卷积网络**沿窗口滑动一个小滤波器，无须逐步遍历窗口。
# 这里的滤波器设置为 `kernel_size: 3`，因此一次卷积可以看到三个连续的结算时点。
# 将**膨胀率**逐级增大的卷积堆叠起来，膨胀率依次为 `1, 2, 4, 8`，也就是说，
# 后续各块在所组合的位置之间依次跳过一个、三个、七个结算时点。
# 这样，只需堆叠少数几层就能回溯很远，无须为每个滞后期各设一个滤波器。每次卷积都是**因果卷积**：
# 在左侧填充，再从右端裁去填充长度，因此每个位置的值只由该位置及此前的位置计算得出。
# 如果模型在窗口内读取了相对于当前位置的未来数据，
# 即使得分很高也毫无意义。
#
# 值得动手算一次感受野，因为膨胀率序列正是按这个计算结果选定的。
# 四个块各自按本块的膨胀率执行两次卷积，因此每个块将覆盖范围扩大
# `2 x (3 - 1) x d`。让 `d` 遍取 `1, 2, 4, 8` 中的值并求和，所得感受野为
# `1 + 4 x (1 + 2 + 4 + 8) = 61` 个结算时点，而声明的回看长度为 60。**这样设计卷积堆栈，
# 最后一个位置就能看到整个窗口**，还多覆盖一个结算时点。如果缩短膨胀率序列，
# 那么无论声明的回看长度有多长，模型都无法看到窗口最早的那一段。
#
# <a id="where-this-differs-from-the-lstm-and-why-it-might-matter-here"></a>
#
# ## 与 LSTM 有何不同，以及这种差异为何可能影响结果
#
# 这两种架构沿时间维度汇总信息的方式有实质性差异。对于这组数据，
# 这个差异不可小看。
#
# - LSTM 从**最后一个**结算时点之后的状态读出预测值，因此窗口早期的信息必须在
#   六十次状态更新中一直保留下来，才能用于预测。
# - 这个 TCN 在输出层之前**对所有位置取平均**，以此汇总各位置的表示。
#   信息无须经过递归传递，窗口早期出现的模式与晚期出现的模式
#   对汇总结果的贡献方式相同。
#
# 对于以天为时间尺度向均值回归的溢价，这两种架构对信号位置提出了不同假设：
# 信号是集中在窗口末端，还是分布在整个窗口？哪种假设正确并不显然，
# 因此两种模型都要拟合，而不预先选定一种。
#
# <a id="same-contract-same-gaps-same-checkpoints"></a>
#
# ## 相同的约定、缺口和检查点
#
# 这里采用相同的请求约定，因此 [`09_dl_lstm`](09_dl_lstm.ipynb) 对观测网格的设定
# 在这里完全适用。网格按每 8 小时一次的资金费结算时点排列，所以回看长度为 60 约合 20 天。
# 如果一个窗口跨过网格中应有但数据中缺失的结算时点，就丢弃整个窗口，不做插补
# （`exclude_windows_crossing_missing_expected_periods`）。因此，模型拟合所用的样本行数是下方约定表中的
# `eligible_rows`，而不是面板总行数。训练共进行 100 轮，
# 每 5 轮保存一个检查点，所得的 20 个检查点各自注册为一个独立的
# 预测标识。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 解释因果填充的用途，以及不用因果填充时，卷积序列模型的得分
#   实际衡量的是什么。
# - 计算膨胀卷积堆栈的感受野，并对照声明的回看长度核验其覆盖范围，
#   而不想当然地认为两者匹配。
# - 说明卷积模型与循环模型沿时间维度汇总信息的方式有何不同，以及为什么
#   这种差异体现了对数据的假设，而不仅是实现方式的选择。
# - 读懂解析后的请求，在开始拟合之前指出将拟合什么模型，
#   以及将使用多少行符合条件的数据。
#
# **参见本书：** 第 19 章，卷积序列模型。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定前向滚动验证的各折。标准运行
# 使用 CUDA，持续集成（CI）中的精简运行不使用 CUDA。
#
# **写入内容：** 每种配置写入一条训练运行记录，每个检查点写入一套完整的验证集预测，
# 这些预测归入一个具名集合，供 [`13_backtest`](13_backtest.ipynb) 读取。
# **模型选择在那里进行，依据是验证集回测的夏普比率。** 本笔记本不做任何排名。

# %%
import os

import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    REGRESSION_LABELS,
    declared_contracts,
    freeze_official_model_population,
    model_request_catalog,
    open_study,
    plan_model_catalog,
    plan_specs,
    run_model_plan,
)
from case_studies.research import population_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
SUPERSEDES_POPULATION: str = "1b444ce334d4"
# 如果本次运行会替换本笔记本自身检查点集合的某一代，这里指定被替换的那一代。
# 上面的 SUPERSEDES_POPULATION 指的是整个案例的正式模型集合，与这里的检查点集合不同：
# 两者分别声明，重新拟合可以更新其中任何一个集合的代次，而不影响另一个。
SUPERSEDES_MODEL_POPULATION: str = "ee303a0e10e2"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABELS = REGRESSION_LABELS
PREVIEW_REDUCTIONS = {}
OVERRIDES = {"device": "cuda"}

# %% [markdown]
# <a id="1-resolve-the-sequence-and-checkpoint-identities"></a>
#
# ## 1. 解析序列和检查点的标识
#
# 以下步骤不拟合模型。目录按 `config_prefix="tcn"` 筛选，因此本笔记本只处理
# `config/training/fwd_ret_8h.yaml` 中声明的卷积配置。
# 同一文件还声明了由
# [`09_dl_lstm`](09_dl_lstm.ipynb) 拟合的另外两种配置。
#
# 约定表直接从已冻结的规格中读取 `gap_policy` 和 `lookback`，
# 不另行复述配置文件，因此表中描述的设置一定与拟合时实际使用的一致。
# 运行前，先将回看长度与本笔记本开头算出的感受野对照核验：
# 如果以后缩短膨胀率序列，两者就不再匹配，窗口中将有一段
# 落在模型的可见范围之外。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
official_population = (
    freeze_official_model_population(
        study,
        supersedes=population_supersedes(
            study,
            name="crypto-validation-predictions-v1",
            declared=SUPERSEDES_POPULATION,
        ),
    )
    if EXECUTION_TIER == "canonical"
    else None
)
requests = model_request_catalog("deep_learning", labels=LABELS, config_prefix="tcn")
requests

# %% tags=["results"]
plan = plan_model_catalog(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides=OVERRIDES,
    preview_reductions=PREVIEW_REDUCTIONS,
)
# 序列是否符合条件取决于解析后的缺口处理策略和回看长度，因此直接从已冻结的规格中
# 读取这两项，无须在此复述配置文件。
resolved_preprocessing = [spec["computation"]["preprocessing"] for spec in plan_specs(plan)]
contracts = declared_contracts(plan).with_columns(
    pl.Series("gap_policy", [step["gap_policy"] for step in resolved_preprocessing]),
    pl.Series("lookback", [step["lookback"] for step in resolved_preprocessing]),
)
contracts.select(
    "label",
    "config_name",
    "gap_policy",
    "lookback",
    "checkpoint_value",
    "eligible_rows",
    "training_hash",
)

# %% [markdown]
# 首次拟合前就记录整个案例的完整模型集合，因此即使某个成员后来训练失败，
# 它也不会悄然从声明时所属的集合中消失。本笔记本只生成其中一个子集，
# 该子集的所有成员都必须在已声明的范围内。

# %% tags=["results"]
if official_population is not None:
    outside = set(plan.expected_prediction_hashes) - set(official_population.members)
    if outside:
        raise RuntimeError(
            f"{len(outside)} declared checkpoints lie outside the official model population"
        )

# %% [markdown]
# <a id="2-execute-the-declared-population"></a>
#
# ## 2. 执行已声明集合中的训练任务
#
# 每种配置都在每一折上拟合，每五轮训练保存一个检查点，每个检查点注册一套
# 完整的验证集预测。完整性检查并非走过场：如果一套预测只覆盖该折大部分符合条件的键，
# 差别就在于样本已经改变，而非结果略差。若在回测中将这套预测与完整的预测集相比，
# 就等于用不同的数据评估两个模型，再比较评估结果。
# 遇到这种情况，程序会抛出异常，不会发布不完整的预测集。

# %% tags=["results"]
execution = run_model_plan(
    plan,
    supersedes=population_supersedes(
        study,
        name="crypto-tcn-validation-predictions-v1",
        declared=SUPERSEDES_MODEL_POPULATION,
    ),
    population_name="crypto-tcn-validation-predictions-v1"
    if EXECUTION_TIER == "canonical"
    else None,
)
catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if (
    catalog.height != len(plan.expected_prediction_hashes)
    or catalog.filter(~pl.col("complete")).height
):
    raise RuntimeError("TCN checkpoint population is incomplete")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "complete",
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **感受野由架构决定，与回看长度无关。** 四个块的膨胀率依次为
#   1, 2, 4, 8，卷积核大小为 3，能覆盖 61 个结算时点；回看长度为 60。如果只改一项
#   而不核对另一项，模型就可能在不知不觉间看不到输入窗口的一部分。
# - **因果填充保证了验证得分的可信度。** 如果不从右端裁去填充长度，
#   每个位置的值就会部分取决于后续位置，验证得分衡量的将是一个
#   已经看过答案的模型。
# - **对各位置取平均，本身就是一种假设。** 这个 TCN 汇总整个窗口的表示，
#   因此它认为窗口早期出现的模式与末端出现的模式同样可用。
#   [`09_dl_lstm`](09_dl_lstm.ipynb) 中的 LSTM 则恰好相反。哪种假设正确，
#   取决于溢价信息位于窗口的哪个部分。这个问题要靠实证检验，
#   答案由回测给出。
# - **批归一化跨窗口汇总统计量，而不是在单个窗口内沿时间维度汇总。** 对一个训练窗口
#   做归一化时，所用统计量来自同一批次的其他窗口，而这些窗口在同一折内的时间位置
#   可能更晚。由于严格遵守各折的边界，验证数据的信息不会进入训练过程。
#   不过，训练目标并非逐窗口计算的纯因果函数。在把结果完全归因于卷积之前，
#   应当了解这一点。
# - **现有历史数据只支持两折验证。** 对于这个模型能在此处学到什么，真正起制约作用的
#   是永续合约可用资金费记录的长度，而非膨胀率序列所能覆盖的范围。
