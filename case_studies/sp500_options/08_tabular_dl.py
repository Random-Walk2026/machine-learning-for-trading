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
# <a id="sp-500-options-tabular-deep-learning"></a>
#
# # 标普 500 期权：表格深度学习
#
# 十年来，梯度提升一直是处理表格数据的常用首选；神经网络多次未能在这类数据上超过它。TabM 是为缩小差距而设计的架构之一，它能获得集成的益处，却不必为每个成员训练整套独立网络。
#
# 所有成员共用一个两层网络，因此特征只需变换一次。成员间的差别施加在其后：每个成员都有一个与共享层输出等长的向量，对激活值逐元素相乘；再由自己独有的末端线性层将缩放后的激活映射为预测。这些向量随机初始化并参与训练，因此每个成员看到的都是同一表示的不同侧重，给出不同答案。模型的预测是它们的均值。集成的价值来自成员间的分歧，而这里每增加一个成员只需多一个向量和一个输出层。
#
# 本笔记本对卖出跨式组合收益拟合预先声明的三种 TabM 规模；每到配置所定的检查点轮次，就发布一个预测集。与 [`07_gbm`](07_gbm.ipynb) 中的提升迭代次数一样，训练轮次属于模型标识：第 50 轮和第 200 轮的同一网络是两个候选，不能当作观察同一候选两次。
#
# **学习目标**
#
# - 在与线性模型、提升模型相同的面板上拟合集成神经网络，从而比较模型族，而不混入输入数据的差异。
# - 把每个检查点作为独立候选发布，说明为什么只保留得分最高的轮次就是一次选择。
# - 固定拟合使用的计算设备，因为设备参与生成训练标识。
#
# **书中对应内容**：第 12 章《用于交易的深度学习》。
#
# **前置步骤**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前滚验证折。
#
# **写入内容**：每个配置一项训练运行，每个检查点一个完整的验证预测集，归入具名集合供 [`11_model_analysis`](11_model_analysis.ipynb) 和 [`12_backtest`](12_backtest.ipynb) 按名称解析。选择所用依据是 `12_backtest` 产生的验证回测夏普比率。此处显示的信息系数仅用于诊断，不作选择。

# %%
# 中文说明
# 拟合标普 500 期权案例已声明的表格深度学习模型集合。
"""Fit the declared S&P 500 options tabular deep-learning population."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    SUPERSEDES_LIVE,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    resolved_model_plan,
    run_model_population,
    supersedes_for_run,
)
from case_studies.sp500_options.research_workflow import (
    declared_dl_device,
    published_dl_device,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
DEVICE: str = ""

# %%
study = open_study("sp500_options", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 拟合哪些标签和模型
#
# 标签集来自案例自身的声明。`config/setup.yaml` 指定网格要拟合的标签，每个标签的 `config/training/{label}.yaml` 菜单列出针对该标签要拟合什么，`declared_labels` 取两者交集。区分二者在这里格外重要：`02_labels` 为其他笔记本写出四个固定期限标签，这些标签已被移出正式遍历，但仍保留完整训练菜单，且每份都声明相同的三种 TabM 规模。如果本笔记本保存一份自己的标签列表，原本可以与声明相符，直到有人只改动其中一处，便会在无人察觉时拟合另一套集合。

# %%
labels = tuple(LABELS) or declared_labels(study, "tabular_dl")
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=labels,
    config_names=CONFIG_NAMES or None,
)
# 每行的 `model_class` 都为空。`case_studies/config/tabm/` 下的 TabM 预设在 `params` 声明架构，没有 `model_class` 键，LightGBM 预设也一样。展示这一列只会让读者面对一列空字段。
configs.drop("model_class")

# %% [markdown]
# 三个配置同时改变两个体现容量的量：每个隐藏层的宽度，以及共享骨干网络的集成成员数。`tabm_s` 宽 64 个单元，有 4 个成员，`tabm_m` 将两者都加倍，`tabm_l` 再分别加倍。三者的 dropout、批量大小、训练轮数及检查点间隔完全相同，所以差异来自模型能表示多少结构、对多少种不同的预测取平均，而非训练时长或力度。

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 均可缩小拟合范围；缩减运行声明的成员不同于正式集合，一旦写入又不可任意修改，故必须以独立名称发布。比较依据是 `(label, config_name)` 对，而非成员数量，因为四个正式遍历之外的菜单各自声明的恰好也是这三种配置。缩减后的集合可能与正式集合大小相同，却没有一个共同成员。
#
# 同一单元还检查设备。同一网络在 GPU 和 CPU 上求和顺序不同，最终权重也不同，所以设备属于计算标识本身。整个集合的设备只在 `config/setup.yaml` 的 `modeling.dl.device` 声明一次，四份深度学习笔记本都从该处读取。因此没有 NVIDIA 显卡时，下个单元会停止，避免悄悄训练另一种模型。要在 CPU 上拟合相同网格，设 `DEVICE="cpu"`，并传入独立的 `POPULATION_NAME`。

# %%
published_device = published_dl_device()
device = declared_dl_device(DEVICE)
# 显示文字：训练设备：`{device}`（声明设备：`{published_device}`）
print(f"training device: {device} (declared: {published_device})")

if (
    narrows_declared_catalog(study, "tabular_dl", configs) or device != published_device
) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not the complete declared catalog on {published_device!r}, so it cannot "
        f"publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 解析过程读取标签和特征文件，计算折边界，确定每次拟合必须预测的准确记录，并固定检查点日程。尚未开始拟合，可以先核查四件事：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都应一致**，表明三个规模使用相同样本，也与线性模型和提升模型笔记本一致。
# - **各行 `folds` 相同**，等于 `05_evaluation` 确定的前滚验证划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本**，末尾留出的测试时段不在可见范围内。
# - **`checkpoints` 是各配置将发布预测的训练状态数。** 乘以表格行数，即得本笔记本即将创建的候选模型数量。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "config_name",
    "feature_count",
    "eligible_entities",
    "eligible_rows",
    "folds",
    "validation_start",
    "validation_end",
    "checkpoints",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合整个集合
#
# `run_model_population` 拟合每一个已解析的请求。每个请求逐折处理，仅在训练行上确定特征填补值及标准化参数，依预定轮数训练网络，并在每个检查点轮次用当时的权重预测该折的验证行。各折预测拼接成覆盖整个验证期的一条序列，每个检查点对应一条。
#
# **每个检查点单独登记为一个预测集。** 若只保留信息系数最高的轮次，就等于先根据验证数据选择，再伪装成训练过程自然得到的结果，与从超参数搜索中挑最好结果却当成单次实验报告是同一种错误。停止轮次也是一个自由参数，必须将它带入比较并计入选择成本。
#
# `SUPERSEDES_POPULATION` 声明本次运行将延续当前名称下发布的谱系。参数纠正后重新拟合时须说明这一点；此值参与集合哈希计算，若成员改变却未指明前代，登记库会拒绝。`SUPERSEDES_LIVE` 可表达相同意图，无须手工填入每次发布都会改变的登记哈希。对读者新克隆的干净副本或预览运行，`supersedes_for_run` 不提供该声明，因为没有既有谱系可供延续。

# %%
population_name = POPULATION_NAME or "sp500-options-tabular-dl-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)

# 显示文字：已拟合 `{len(execution.runs)}` 个配置
print(f"{len(execution.runs)} configurations fitted")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每行为一个配置和一个检查点。`ic_mean` 是**信息系数**：在每个验证日分别按模型预测和之后实现的收益给仓位排序，计算两组名次的相关系数，再在验证期内平均这些每日相关系数。它描述预测，在这里及下游均不作选择依据。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("config_name", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("tabular execution returned a partial checkpoint")
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
if catalog.get_column("label").n_unique() > 1:
    raise NotImplementedError(
        "this notebook charts one label; facet the figure before adding a sweep variant"
    )
# 显示文字：共 `{catalog.height}` 个候选模型，来自 `{catalog.n_unique('config_name')}` 个配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每个配置有 `{catalog.n_unique('checkpoint_value')}` 个检查点
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select("config_name", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "full_coverage")

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮数会怎样
#
# 每条曲线展示一个配置的样本外信息系数如何随训练推进而变化。保留检查点这个维度，就是为了得到这幅图，并区分一个训练终点数值分辨不出的两种情况。
#
# 曲线先升后降，说明最佳点位于训练过程内部：网络起初仍在学习，后来开始牺牲验证折表现去拟合训练窗口。若曲线毫无趋势地在零附近摆动，说明可能一开始就没有可学的信号，所谓最高点只是噪声碰巧达到峰值之处。两者都能产生看起来不错的最大值，因此不能只把最大值带到下一阶段。

# %%
curves = catalog.filter("full_coverage").sort("config_name", "checkpoint_value")
sizes = {"tabm_s": COLORS["blue"], "tabm_m": COLORS["amber"], "tabm_l": COLORS["copper"]}
fig_curves = go.Figure()
for config_name in curves.get_column("config_name").unique(maintain_order=True):
    series = curves.filter(pl.col("config_name") == config_name)
    fig_curves.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=config_name,
            line=dict(color=sizes.get(config_name, COLORS["neutral"]), width=1.8),
        )
    )
fig_curves.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：各集成规模的验证集信息系数与训练轮数
fig_curves.update_layout(
    title="Validation information coefficient against training epoch, by ensemble size",
    height=520,
    width=1000,
    margin=dict(t=70),
    legend=dict(font=dict(size=10)),
)
# 显示文字：已完成训练轮数
fig_curves.update_xaxes(title_text="Training epochs completed")
# 显示文字：平均截面 IC（验证期）
fig_curves.update_yaxes(title_text="Mean cross-sectional IC (validation)")
# 显示文字：折线图展示平均截面验证 IC 随训练轮次的变化，每条线代表预先声明的一种 TabM 集成规模。
show_plotly_with_alt(
    fig_curves,
    "Line chart of mean cross-sectional validation information coefficient against training "
    "epoch, one line per declared TabM ensemble size.",
)

# %% [markdown]
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志只读。如需添加运行，请在工作区中打开本案例。工作区保存自己的登记库和产物，并读取相同的标签和特征。
#
# ```python
# study = open_study("sp500_options", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "tabular_dl", config_names=["tabm_s"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-tabm-v1")
# ```
#
# 若要拟合新配置，在 `case_studies/config/tabm/tabm_xl.yaml` 添加预设，并将 `tabm_xl` 列入该标签菜单的 `tabular_dl:` 项。修改已有预设会改变该配置的标识，因此新结果会另行登记为一条记录，旧记录也会保留。
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 检查点是模型标识的一部分。发布所有检查点，再由下游回测选择，就能在比较中核算这次选择的成本。只报告一个看似来自单次实验的数值，会掩盖这项成本。
# - 凡是参与标识计算的内容都要预先固定。以计算设备为例，如果运行时根据现有硬件自动选择设备，同一笔记本在不同机器上就会得到不同的训练标识。
# - 标签集只在一处声明。如果笔记本另存一份标签列表，两者起初会一致，但声明一旦变更，笔记本就会在没有提示的情况下拟合另一个集合。
#
# **已知局限**：沿容量这一维度比较三种规模，仅用于演示如何改变容量。本实验没有进行 TabM 超参数搜索，dropout、学习率和网络深度始终保持各自的预设值。这里展示的 IC 汇总了各折的数据，没有给出不确定性区间。`11_model_analysis` 会在比较预测时考虑不确定性。
