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
# <a id="does-the-premiums-path-carry-more-than-its-summaries"></a>
#
# # 溢价路径是否比其汇总指标包含更多信息？
#
# [`06_linear`](06_linear.ipynb) 用设计矩阵拟合了模型。矩阵中的大多数列都从不同角度度量同一个经济量：**溢价**，即永续合约价格与现货价格之差，也是计算资金费用的依据。其中一些列是为概括溢价近期*路径*而人工设计的指标：六种时间跨度上的变化量、四种时间跨度上的波动率、两个窗口内的 z 分数，以及三个窗口内的分位数位置。每一列都把一段历史压缩为一个数，压缩方式由人选定。
#
# 序列模型无需沿用这些压缩方式。它按时间顺序读取每个特征在最近 60 个结算时点的观测值，自行学习如何概括这个窗口。因此，本笔记本和 [`10_dl_tcn`](10_dl_tcn.ipynb) 要用数据回答的问题很具体：**在本案例中，模型学到的路径表示能否胜过人工设计的路径表示？** 这里问的不是“神经网络是否有用”。设计矩阵已经包含相当多的路径信息，序列模型需要与这样的模型比较才能证明自身的价值，仅仅胜过一个朴素基线还不够。
#
# 这里按同一请求拟合两种架构：
#
# - **NLinear** 是基线，其结构刻意设计得极其简单。它先从每个窗口的所有值中减去该窗口的最后一个值，对所得差值做一次线性映射，再加回先前减去的值。它没有循环结构、门控机制或非线性变换。设置这个基线，是为了让“LSTM 表现更好”有明确的含义：它必须胜过按相同顺序读取同一窗口的最简单模型。在金融序列上，许多已发表的架构都未能跨过这道门槛。
# - **LSTM** 是循环模型，有两层，隐藏状态维度为 64，dropout 率为 0.1。它按结算时点逐步处理窗口，将每一步的状态传到下一步。因此，与 NLinear 不同，它原则上能表示窗口前期与后期事件之间的相互作用。
#
# 两者遵循同一套请求约定：特征顺序、数据划分、观测缺失处理策略和检查点保存计划都相同。**这正是在同一本笔记本中运行两种模型的用意。** 如果两者在后续回测中的表现不同，差异就来自架构，因为其他条件都保持一致。
#
# <a id="the-grid-is-8-hourly-and-gaps-in-it-are-real"></a>
#
# ## 观测网格以 8 小时为间隔，其中确实存在缺口
#
# 永续合约每 8 小时结算一次资金费用，本案例按这个结算频率设置观测网格。因此，回看长度为 60 指的是 **60 个结算时点，约 20 天**，不是 60 天，也不是文件中恰好相邻的 60 行。
#
# 这一区别在本案例中会产生实际影响。永续合约可能退市、暂停交易或刚刚上市，交易所的历史记录也有缺口。如果取相邻的 60 *行*来构建 60 根 K 线的窗口，那么遇到两天的中断时，窗口会悄然拼接中断前后的记录，让模型把不连续的跳变当作正常的时间步。以下每个请求解析出的策略都是 `exclude_windows_crossing_missing_expected_periods`：如果窗口跨过网格中应有、但数据中缺失的结算时点，就**丢弃该窗口，不做插补**。约定表中的合格行数是应用这条规则后剩下的行数，小于面板总行数。
#
# <a id="a-checkpoint-is-a-model-not-a-progress-marker"></a>
#
# ## 每个检查点都是一个模型，而非单纯的进度标记
#
# 每种配置训练 100 轮，每 5 轮保存一次状态，因此各自产生 20 个检查点。**每个检查点都有独立的预测标识**，可供后续回测选择。这里实现早停的方式不是按规则中止训练，而是保留一组检查点供后续选择。因此，首次拟合前就要冻结候选集合：即使某个检查点在训练后表现不佳，它也仍属于最初声明的集合，评判其表现时，不能悄然将它从候选总数中扣除。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 解释为什么在不规则观测网格上使用序列模型时需要声明预期的观测频率，以及仅按行是否相邻来构建窗口会出什么问题。
# - 阅读解析后的序列请求，在拟合开始前指出本次运行实际采用的回看长度、缺口处理策略和合格行数。
# - 说明按计划保存检查点有何作用，以及为什么要为每个检查点单独登记一个预测集，而不只登记最后一个或表现最好的一个。
# - 理解为什么评估循环模型时，恰当的对照是遵循同一序列约定的线性基线，以及为什么胜过横截面模型说明的是另一回事。
#
# **书中对应内容：** 第 19 章，用于时间序列的循环神经网络。
#
# **先决条件：** [`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已完成向前滚动验证的分折。标准运行使用 CUDA，持续集成（CI）中的精简运行不使用 CUDA。
#
# **写入内容：** 每种配置写入一条训练运行记录，每个检查点写入一个完整的验证预测集。结果保存在 `run_log/registry.db` 中以及 `run_log/training/` 和 `run_log/predictions/` 下，统一归入一个具名候选集合。
# [`13_backtest`](13_backtest.ipynb) 读取该集合，按验证集上的回测夏普比率进行选择。**选择在回测笔记本中进行，不在这里进行。** 本笔记本不做任何排名。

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
# 如果本次运行替换了本笔记本自身的某一代检查点集合，此处指定被替换的那一代。
# 上面的 SUPERSEDES_POPULATION 则指整个案例的正式模型集合。
# 两者分别声明，重新拟合可以更新其中任意一个，而不影响另一个。
SUPERSEDES_MODEL_POPULATION: str = "f3168d150e27"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABELS = REGRESSION_LABELS
PREVIEW_REDUCTIONS = {}
OVERRIDES = {"device": "cuda"}

# %% [markdown]
# <a id="1-resolve-the-sequence-and-checkpoint-identities"></a>
#
# ## 1. 解析序列与检查点的标识
#
# 本单元格不拟合模型。`model_request_catalog` 读取本案例为回归标签声明的配置，返回从中解析出的请求。随后的计划将这些请求与磁盘上的数据绑定，并为每个请求计算标识。训练前查看解析后的计划，才能审计本次运行：如果回看长度、缺口处理策略或合格行数与预期不符，此时就能发现，无需等到拟合结束。
#
# `config_prefix=("nlinear", "lstm")` 将本笔记本的范围限定为上文讨论的两种架构。`config/training/fwd_ret_8h.yaml` 中与它们一同声明的 TCN 由 [`10_dl_tcn`](10_dl_tcn.ipynb) 按同一约定拟合。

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
requests = model_request_catalog("deep_learning", labels=LABELS, config_prefix=("nlinear", "lstm"))
requests

# %% [markdown]
# 下表列明本次运行即将执行的内容。`gap_policy` 和 `lookback` 直接从冻结的规格中读出，无需再从配置文件抄录，因此表中内容与拟合时实际使用的设置一致。`eligible_rows` 是应用缺口规则后保留的窗口终点数，也就是模型拟合时的有效样本量。这个数总是小于面板总行数，说明这里的序列模型实际见过多少数据时，应引用这个数。

# %% tags=["results"]
plan = plan_model_catalog(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides=OVERRIDES,
    preview_reductions=PREVIEW_REDUCTIONS,
)
# 序列是否合格取决于解析后的缺口处理策略和回看长度，因此应从冻结的规格中读取这两项，无需在这里抄录配置文件。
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
# 首次拟合前就记录整个案例的完整候选集合，这样即使某个成员随后训练失败，也不能从最初声明的集合中悄然消失。本笔记本生成其中一个子集，该子集的所有成员都必须在声明范围内。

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
# ## 2. 执行已声明候选集合的训练计划
#
# 适配器在每一折上拟合每种配置，每五轮训练写入一个检查点，并为每个检查点登记一个完整的验证预测集。拟合后的状态与其摘要值一同保存，只有摘要值匹配时才会复用缓存状态。因此，恢复运行时，不会在代码变更已使某个状态失效的情况下悄然从该状态继续。
#
# 下面的完整性检查至关重要。只有覆盖所属折中每个合格验证键的预测集才是 `complete`。只覆盖大部分键，意味着样本变了，而不仅仅是结果稍差。将其与完整预测集比较，就等于比较在不同数据上得到的测量结果。如果候选集合中出现这样的预测集，程序会抛出异常，不发布该集合。

# %% tags=["results"]
execution = run_model_plan(
    plan,
    supersedes=population_supersedes(
        study,
        name="crypto-lstm-validation-predictions-v1",
        declared=SUPERSEDES_MODEL_POPULATION,
    ),
    population_name="crypto-lstm-validation-predictions-v1"
    if EXECUTION_TIER == "canonical"
    else None,
)
catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if (
    catalog.height != len(plan.expected_prediction_hashes)
    or catalog.filter(~pl.col("complete")).height
):
    raise RuntimeError("sequence baseline and LSTM checkpoint population is incomplete")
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
# - **窗口是否合格取决于声明的观测频率，而非数据行是否相邻。** 由 60 根 K 线构成的窗口对应 60 个预期的结算时点，相邻时点间隔 8 小时。如果窗口跨过数据中缺失的结算时点，就会被丢弃。因此，`eligible_rows` 小于面板总行数，报告样本量时应使用这个数，而非面板总行数。
# - **线性基线才是有意义的对照。** NLinear 遵循同一约定，按相同顺序读取同一窗口，而且完全没有循环结构。如果 LSTM 未能胜过它，就没有证据表明循环结构在这组数据上带来了好处。
# - **每个检查点都是一个模型。** 每种配置有二十个检查点，每个检查点都以独立的预测标识登记。[`13_backtest`](13_backtest.ipynb) 按验证集上的回测夏普比率从中选择。如果在报告最佳检查点的得分时，把它当作单个模型取得的成绩，就等于把二十次抽取的最大值当成一次测量的结果。
# - **历史记录短，验证折也少。** 本案例可用的永续合约资金费历史数据仅支持两个验证折。隐藏状态含 64 个单元的双层 LSTM，其建模容量远超这两个验证折的 8 小时频率面板数据所能辨识的范围。这里靠 dropout 和检查点集合发挥正则化作用。如果历史记录更长，对这种正则化的需求就不会这么迫切。
# - **固定回看长度是一项建模假设，而非中性的默认设置。** 六十个结算时点约合二十天。无论模型要捕捉的资金费周期有多长，其结构都决定了它无法看到对窗口开始之前事件的任何依赖。
