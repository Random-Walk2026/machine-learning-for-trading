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
# <a id="sp-500-options-nlinear"></a>
#
# # 标普 500 期权：NLinear
#
# 本笔记本在拟合 NLinear 成员之前，先为包含三种序列模型的完整集合建立快照。`09a_lstm` 和 `09b_patchtst` 在同一不可变集合上执行其余预先声明的成员。每个配置中的全部检查点均保留模型分析与回测资格。
#
# 前置笔记本：`03_financial_features`、`04_model_based_features`、`05_evaluation`。

# %%
# 中文说明
# 在已声明的标普 500 期权序列模型集合内拟合 NLinear。
"""Fit NLinear within the declared S&P 500 options sequence population."""

import polars as pl

from case_studies.research import supersedes_for_run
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
    snapshot_official_model_catalog,
)

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
DEVICE: str = ""

SEQUENCE_CONFIGS = ("nlinear", "lstm_h64", "patchtst")
POPULATION_NAME: str = ""
SUPERSEDES_POPULATION: str = "7a9dc8881c9e"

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
# <a id="complete-sequence-request-population"></a>
#
# ## 完整的序列请求集合
#
# 在第一个成员开始执行前，先解析整个案例的清单。正式运行会为全部“配置–检查点”标识建立快照，确保即使有成员失败，也不会从后续分析中无声消失。
#
# **一个名称同一时间只对应一个版本。** 只有本笔记本写入这一集合；`09a_lstm` 和 `09b_patchtst` 执行已有快照的成员。一旦训练标识改变，各预测哈希也会随之改变。本次计算得到的成员便与该名称下旧快照所声明的成员不同，另外两份笔记本就会拒绝自己得到的未声明结果。`SUPERSEDES_POPULATION` 指明本次取代的快照，其值也参与集合哈希计算。本次填入的值就是要退役的快照；仅当该名称下首次建立快照时才留空。
#
# 若既有名称下的成员清单改变，而参数未指明当前快照，`create` 就会拒绝写入。依靠该参数，集合才可刷新。过去没有它时，重新拟合会在写入阶段停下并显示所需哈希；拒绝本身是合理的，但笔记本却无从据此办理更新。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
all_requests = model_request_catalog(
    "deep_learning",
    labels=ALL_LABELS,
    config_names=SEQUENCE_CONFIGS,
)
all_resolved = resolve_model_requests(
    study,
    all_requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved_model_plan(all_resolved)

# %% [markdown]
# <a id="execute-nlinear"></a>
#
# ## 执行 NLinear
#
# NLinear 与其他序列配置采用相同的序列构造方法，避免窗口跨越时间序列中的间断。它们也使用相同的折边界，以及相同的拟合状态持久化、重启和合格键精确核验机制。

# %%
nlinear_resolved = tuple(
    request for request in all_resolved if request.spec["config_name"] == "nlinear"
)
if len(nlinear_resolved) != 1:
    raise ValueError("the sequence population must contain exactly one NLinear request")

if EXECUTION_TIER == "canonical":
    population = snapshot_official_model_catalog(
        study,
        all_requests,
        population_name=population_name,
        resolved_requests=all_resolved,
        supersedes=supersedes_for_run(
            study,
            population_name=population_name,
            declared=SUPERSEDES_POPULATION or None,
            execution_tier=EXECUTION_TIER,
        ),
    )
    execution, population = run_official_model_subset(
        study,
        nlinear_resolved,
        population=population,
    )
else:
    if not WORKSPACE or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, nlinear_resolved)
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
    raise RuntimeError("NLinear execution returned a partial checkpoint")
catalog

# %% [markdown]
# NLinear 的检查点产物已完整。待 `09a_lstm` 和 `09b_patchtst` 发布各自声明的成员后，正式序列集合才算补齐。
