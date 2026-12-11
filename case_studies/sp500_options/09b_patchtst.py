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
# <a id="sp-500-options-patchtst"></a>
#
# # 标普 500 期权：PatchTST
#
# 本笔记本拟合 `09_deep_learning` 的序列集合快照中预先声明的 PatchTST 成员。发布所有 PatchTST 检查点之后，还会确认 NLinear、LSTM 和 PatchTST 的完整集合都已就绪。
#
# 前置笔记本：`09_deep_learning` 和 `09a_lstm`。
#
# **为何由一本笔记本声明集合，再由多本逐步填充。** 在任何成员开始拟合前，一次性声明全部成员，防止根据结果增减模型族。这里拟合最后一个既定成员，再检查三个模型族均已存在。只有这时，下游才可以读取整个集合。
#
# <a id="what-this-model-is-and-how-it-differs-from-the-lstm-beside-it"></a>
#
# ## 这个模型是什么，与旁边的 LSTM 有什么区别
#
# PatchTST 将回看窗口切为固定长度的片段，每个片段嵌入为一个 token，再用注意力计算每个 token 与其他各 token 的关系。LSTM 逐日读取窗口、向前传递状态；PatchTST 一次看到整个窗口，自行学习应关注哪些部分。
#
# **这种差异有什么好处。** 循环模型要把遥远交易日的信息带到当前，必须依次经过中间的每一天；注意力则可直接访问，因此更容易表达依赖窗口中两段相隔较远时期的模式。窗口各部分的计算还可并行，循环模型的递推在结构上必须有先后顺序。
#
# **代价是什么，为何两者都运行。** 注意力本身不知道昨天比上个月更接近今天，顺序须从位置嵌入学习。它还需要用同样多的数据拟合更多参数。让两者使用相同候选范围和验证折，才算真正比较期权数据上的序列模型，任何一方都可能表现较差。

# %%
# 中文说明
# 拟合标普 500 期权案例中已声明的 PatchTST 请求。
"""Fit the declared S&P 500 options PatchTST request."""

import polars as pl

from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    declared_dl_device,
    model_request_catalog,
    open_study,
    published_dl_device,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_subset,
    run_resolved_model_requests,
)

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
DEVICE: str = ""

POPULATION_NAME: str = ""

# %% [markdown]
# <a id="the-device-the-population-was-fitted-on"></a>
#
# ### 拟合这个集合时采用的设备
#
# 同一网络在 GPU 与 CPU 上求和顺序不同，得到的权重也不同，设备因此属于训练标识的一部分。正式集合所用设备只在 `config/setup.yaml` 的 `modeling.dl.device` 中声明一次，四份深度学习笔记本都从那里读取。机器没有 NVIDIA 显卡时会在这里停止，防止悄悄改为拟合另一组模型。若要用 CPU 拟合同样的请求，请设置 `DEVICE="cpu"`，并为新集合指定独立的 `POPULATION_NAME`。

# %%
CANONICAL_POPULATION_NAME = "sp500-options-sequence-validation-v1"

published_device = published_dl_device()
device = declared_dl_device(DEVICE)
population_name = POPULATION_NAME or CANONICAL_POPULATION_NAME
if device != published_device and population_name == CANONICAL_POPULATION_NAME:
    raise ValueError(
        f"this run fits on {device!r}, not the published {published_device!r}, so its "
        f"identities are not the ones {CANONICAL_POPULATION_NAME!r} holds; pass "
        f"POPULATION_NAME to give them a population of their own"
    )
# 显示文字：训练设备：`{device}`（声明设备：`{published_device}`）
print(f"training device: {device} (declared: {published_device})")

# %% [markdown]
# <a id="declared-request"></a>
#
# ## 已声明的请求
#
# **这些设置决定什么。** `lookback: 60` 与 `patch_size: 16` 共同决定 token 的构成：六十个交易日的窗口被切成少数片段，而非六十个单独的时间步。这样注意力在此处的计算成本可承受，也限制了时间分辨率，因为注意力不把片段内部各点区分为单独的 token。`d_model: 64` 是每个片段嵌入的宽度，`n_heads: 4` 是并行学习的注意力模式数，使模型可以关注多种关系，而不是把它们平均成一种。`n_layers: 2` 将这一结构堆叠两层。`dropout: 0.1` 与 LSTM 使用相同的正则化强度，这是有意的：若正则化不同，就无法单独比较架构。
#
# **配置从预设读取**，避免相同架构在不同章节中悄悄变样。
#
# **每个标签都要拟合**，因为下游同时跨标签与配置排名；没有候选的标签既无法被选中，也不能据此被排除。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
requests = model_request_catalog(
    "deep_learning",
    labels=ALL_LABELS,
    config_names=("patchtst",),
)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved_model_plan(resolved)

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行与核验
#
# 共享序列执行器统一负责构造不跨间隔的窗口、逐折拟合、重载拟合状态、发布检查点、中断恢复及精确核验合格键。
#
# **检查点本身是配置的一部分。** 共训练 100 轮，每五轮发布检查点，因此一个请求会产生二十个评分候选。验证表现不随训练时长单调变化，哪一轮达到峰值是读者有权核查的拟合属性。看完表现才挑最佳轮次属于选择，而选择只在下游基于回测进行一次。
#
# **不跨间隔指窗口绝不跨越验证折边界。** 交给模型的序列必须在验证窗口开启前截止，否则模型状态会带入待评分时期的信息。共享执行器统一构造这些窗口，避免各份笔记本在重写同一规则时出现难以察觉的偏差。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_subset(
        study,
        resolved,
        population=population_name,
        require_population_complete=True,
    )
else:
    if not WORKSPACE or not PREVIEW_REDUCTIONS:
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
).sort("checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("PatchTST execution returned a partial checkpoint")
catalog

# %% [markdown]
# 正式序列模型集合已完整，可用于模型分析和回测。这里不比较配置，也不选择检查点。
#
# **怎样才叫完整，为何需要核验。** 三个模型族的每个既定检查点，都必须在资格规范声明的所有记录上给出预测，不多也不少。只完成一部分的检查点会被拒绝发布。若拿它与覆盖完整面板的模型比较，得出的差异无法解释；读者查看结果时，也看不见缺失的那部分。
#
# **三个模型族属于同一资格组，因此可相互比较。** 它们都需要同样的六十个交易日窗口才能给标的评分，所以符合资格的是同一组记录，数值差异可以归于模型。但这不适用于从标的第一条记录便能评分的截面模型；`11_model_analysis` 正因此按资格分组。
#
# **目前已证实什么。** 三个架构均在相同的折、时间窗口和标签上拟合，每个发布的检查点都已登记且完整。到此没有进行排名。读者已有比较序列模型在期权数据上表现所需的材料；究竟哪个模型族更好，要由回测回答。
