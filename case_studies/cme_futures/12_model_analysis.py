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
# <a id="cme-futures-model-analysis"></a>
#
# # CME 期货：模型分析
#
# 本笔记本读取 `06_linear` 至 `10b_stochastic_discount_factor` 生成的完整正式模型集合。每行都保留模型族、配置、标签、检查点、交叉验证折的划分约定、训练标识和预测标识。空标签不会被归入其他预测期限，不同检查点也不会合并到同一个模型标签下。
#
# IC 衡量某个配置在一个决策日能否正确地对各品种进行横截面排序。这里不凭 IC 做任何筛选：每行都会进入 `13_backtest` 的等权验证回测，届时根据夏普比率进行选择，检查点也是选择的一部分。
#
# `ic_mean` 和 `ic_t` 容易混淆，需要明确两者的定义。两者都**跨折计算**：`ic_mean` 是各折横截面 IC 的平均值，`ic_t` 则是该均值除以同一组五个数的*标准误*。标准误等于这些数的标准差除以有效数值个数的平方根，并非标准差本身。下表中的 `ic_std` 是标准差，因此要用这两列复算 `ic_t`，还需要乘上 `sqrt(n_folds_ic)` 因子。
#
# 注册表还使用逐日 IC 序列及其 HAC 标准误计算用于统计推断的统计量，但读取预测结果的接口没有提供这个统计量，因此下表未列出。表中列出的是 `ic_n_days`，即可以算出 IC 的验证日期数。如果某个配置在部分日期对各品种给出的预测值几乎相同，那么计算其 `ic_mean` 时能用的日期就更少。只看 `ic_mean` 而不看 `ic_n_days`，就容易把日期覆盖不全造成的假象当成领先表现。

# %% [markdown]
# <a id="what-an-information-coefficient-measures-and-what-it-cannot"></a>
#
# ## 信息系数能衡量什么，不能衡量什么
#
# 下表的所有指标都以信息系数（IC）为基础，因此在读表之前，有必要先弄清这个数的确切含义。
#
# 在一个决策日，每个品种都有一个预测收益率，事后也能观察到它实际取得的收益率。IC 就是这两组收益率之间的秩相关系数。它刻意只回答一个问题：模型把这些品种的**顺序排对了吗**？它不考察预测值有多接近实际值，也无法考察这一点。只要排序相同，即使模型给每个品种预测的收益率都只有真实值的百分之一，它的得分也与准确预测收益率水平的模型完全相同。
#
# 对于这里的策略，这种只看排序的做法正合其用。`13_backtest` 中的回测等权做多排名靠前的品种、做空排名靠后的品种，因此排序就是全部输入，建仓前就已舍弃预测值的大小。如果一个诊断指标会给准确预测收益率水平的模型加分，它衡量的就是策略根本用不到的东西。
#
# **IC 先按决策日分别计算，再取平均，绝不把所有观测合并计算。** 如果把所有品种在所有日期的观测合在一起计算一个相关系数，就可能把一段时间内整个市场的同步涨跌误认为模型区分品种的能力。例如，若把不同日期的横截面堆叠起来，即使模型在普涨日给各品种随机排序，预测值与实际结果仍会表现出一致性。在同一日期内计算相关系数，再对各日结果取平均，自然就能消除共同变动，因为当天每个品种的共同变动都相同。
#
# <a id="why-a-good-ic-is-a-small-number"></a>
#
# ### 为什么好的 IC 数值也很小
#
# 有预测建模背景的读者初看这些数值，可能会感到失望。对于月度预测期限的股票或期货，0.03 到 0.05 的 IC 已经代表真实可用的信号，能持续达到 0.10 就非常出色。这并非给薄弱的结果找借口。预测一个几乎完全由噪声主导的量，即使预测有效，结果也就是这样。策略优势来自在众多品种和日期上持续施加小幅的配置倾斜，无须在某个特定品种或日期上预测准确。这些小幅倾斜累积起来有多大效果，由 `13_backtest` 衡量，本笔记本不作计算。
#
# <a id="why-the-ranking-diagnostic-selects-nothing"></a>
#
# ### 为什么不用排序诊断筛选模型
#
# 高 IC 并不意味着策略可用于实际交易，这正是本笔记本标题所指的界限。一个配置即使能很好地给横截面上的品种排序，也可能亏损：如果相邻两次决策的排名频繁变动，由此产生的换手成本就会超过配置倾斜带来的收益。如果预测能力完全集中在流动性最差的品种上，就无法按回测假定的价格建仓。IC 看不出这两个问题，因为它根本不涉及持仓。
#
# 因此，这里不作任何选择。目录中的每一条完整记录都会进入等权验证回测，届时按夏普比率进行选择，检查点也在选择范围内。读者可以在这里形成对回测表现的预期，更有价值的是留意后续回测在哪些地方偏离了预期。整个案例中信息量最大的一行，就是排序表现好、回测表现却差的配置，因为两者之间的落差恰好体现了换手和可交易性的影响。

# %%
# 中文说明
# 分析 CME 期货的完整模型目录和因果分析结果目录。
"""Analyze complete CME futures model and causal result catalogs."""

import json

import numpy as np
import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    CASE_STUDY,
    MODEL_POPULATION_NAMES,
    official_prediction_catalog,
    open_study,
    product_universe_table,
)
from case_studies.research import CausalResult, require_declared_menu_coverage
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="complete-prediction-catalog"></a>
#
# ## 完整预测目录
#
# 六份正式模型集合快照均在相应模型运行前创建。打开全部六份快照并调用 `require_complete`，就能确保某个配置或检查点运行失败时，不会仅仅因为另一行恰好运行完成，就从分析中消失。

# %%
if EXECUTION_TIER == "preview" and WORKSPACE is None:
    raise ValueError("preview execution requires WORKSPACE")
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
universe = product_universe_table()
universe

# %% [markdown]
# 正式分析读取已发布的六份模型集合快照，这正是在模型运行前冻结快照的目的。预览运行没有可供读取的已发布模型集合。它只在缩小的范围内重新执行，产生的记录仅存在于自己的工作区，而且按设计排除在所有正式模型集合之外。因此，预览运行读取自身完整的验证预测结果，并跳过下文与已声明训练清单的核对。预览原本就只拟合指定的子集，若进行核对，每个省略的配置都会导致核对失败。

# %%
if EXECUTION_TIER == "canonical":
    catalog = official_prediction_catalog(study, MODEL_POPULATION_NAMES)
else:
    catalog = (
        study.predictions.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("split") == "validation")
            & pl.col("complete")
        )
        .sort("label", "family", "config_name", "checkpoint_kind", "checkpoint_value")
    )
    if catalog.is_empty():
        raise RuntimeError("preview execution registered no complete validation predictions")


def _feature_count(spec_json: str) -> int:
    spec = json.loads(spec_json)
    computation = spec.get("computation", spec)
    return len(computation.get("feature_names") or [])


analysis = catalog.with_columns(
    pl.col("spec_json").map_elements(_feature_count, return_dtype=pl.Int64).alias("feature_count")
).select(
    "family",
    "config_name",
    "label",
    "checkpoint_kind",
    "checkpoint_value",
    "feature_count",
    "ic_mean",
    "ic_t",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
)

# %% [markdown]
# <a id="every-declared-model-is-here"></a>
#
# ### 这里包含所有已声明的模型
#
# 每个执行建模任务的笔记本只检查是否生成了**它自己**要求的全部结果，所以任何笔记本都发现不了所有笔记本均未请求的配置。清单中无人负责的条目不会发布任何结果，但各项完整性检查仍会通过。只有在这里，各模型族才重新汇集，因此也只有在这里才能检查这种遗漏。`require_declared_menu_coverage` 将 `(family, label, config_name)` 与训练清单双向核对：如果模型集合遗漏了已声明的模型，或包含任何清单均未声明的模型，都会抛出异常。
#
# 该函数会返回明确排除的行，因此读者可以直接看到本笔记本缺少哪些条目，无须凭信任接受结果。`causal_dml` 不参与比较，因为它不属于预测模型族。这一归类由适配器注册表确定，而非由这里的一份列表决定。

# %%
if EXECUTION_TIER == "canonical":
    excluded = require_declared_menu_coverage(analysis, case_study=CASE_STUDY)
else:
    excluded = analysis.clear()
excluded

# %% tags=["results"]
analysis.sort("label", "family", "config_name", "checkpoint_value")

# %% [markdown]
# <a id="interpretation-boundaries"></a>
#
# ## 如何解读这些结果
#
# 下表比较在既定滚动前推验证方案下得到的排序诊断指标。在筛选配置之前，回测引擎会计算组合收益率和交易成本，确定合约持仓数量，并执行移仓。
#
# 这一区分应当作为一条规则，而不只是附带的提醒：**本笔记本中的每个量都描述预测结果，而对选择起决定作用的每个量都描述投资组合。** 预测本身没有仓位大小、持有期、融资安排或成交价格。这些因素在 `13_backtest` 中才会引入，而且可能彻底改变下表的排序。因此，这里的排名只是对回测结果的一种假设，不能当作回测结果的预览。
#
# 后续若使用保形加权来分配仓位，校准会按时间顺序进行，只使用此前的验证观测值。它采用校准窗口内的尺度以及有限样本中取较高秩的顺序统计量。它既不会在评估折上拟合尺度，也不会在校准前合并所有折。

# %% [markdown]
# <a id="causal-diagnostics"></a>
#
# ## 因果诊断
#
# 双重机器学习回答的问题不同于预测。处理效应以配置中指定的混杂因素为条件进行估计，HAC 不确定性估计则遵循决策的时间顺序。协方差估计器一旦失败，所得结果不会被改标为 HAC 结果。只有共享运行程序返回有限的 HAC 标准误，结果才算完整。
#
# **下表的 `refutation_p` 列不能证明这些效应通过了安慰剂检验。**
# 证伪检验在每个品种内部以连续区块为单位进行置换，共享运行程序将区块长度设为 `max(label_buffer, treatment_window)`。这里 `causal.treatment_window` 为 1，因此区块长度由标签缓冲期决定：在已登记的记录中，`fwd_ret_21d` 使用 21 期区块，`fwd_ret_5d` 使用 5 期区块。这两个长度都不是 `carry_pct` 本身的属性。下面的代码单元用本案例的特征面板衡量该特征自身的持续性：先在各品种内去均值，再汇总品种内的观测对计算自相关，以免把品种之间的水平差异误当成单个品种内部的持续性。由于区块长度按交易日计，每个品种在每个交易日只取一行。
#
# **两个区块长度对应自相关曲线上截然不同的位置，因此这一问题对其中一个标签的影响要大得多。** 判断区块长度是否合适，应看相应滞后期的自相关，而非半衰期，因为实际衰减比 AR(1) 半衰期所暗示的更慢。具有相同滞后 1 期自相关的 AR(1) 过程，到滞后 5 期时自相关会降至 0.38，到滞后 21 期时会降至 0.02，而面板中的相应数值为 0.52 和 0.14。因此，半衰期只是持续性的下界，不能作为衡量区块长度的标尺。`fwd_ret_5d` 使用 5 个交易日的区块，在这一滞后期自相关仍为 0.52，因此区块置换未能保留一部分真实的依赖关系。这样的安慰剂比真实数据更容易被超越，导致 `fwd_ret_5d` 的经验 p 值偏向零，本笔记本没有量化偏差的大小。`fwd_ret_21d` 使用 21 个交易日的区块，在这一滞后期自相关为 0.14，到滞后 63 期时已与零无法区分。因此，该区块涵盖了大部分依赖关系，这一问题对它的影响也相应较小。
#
# **这一列现在报告的结果已经变了，值得弄清原因。** `fwd_ret_5d` 原先为 0.0396，`fwd_ret_21d` 原先为 0.0099，后者等于 1/101，是抽样 100 次所能报告的最小值。证伪检验现在比较 HAC t 统计量，而不再直接比较原始效应估计值。原因是控制变量无法预测置换后的处理变量，其残差保留了处理变量几乎全部的方差，而该方差正是第二阶段估计效应时的分母。因此，此前估计每个安慰剂效应所用的分母都大于估计观测效应所用的分母。在拟合结果完全相同的情况下，修正比较方法后，`fwd_ret_5d` 变为 0.5545，`fwd_ret_21d` 变为 0.2673，两者的检验结果均为 `Fails`。上述区块长度造成的 p 值偏小是另一个尚未修正的问题，主要影响 `fwd_ret_5d`。无论如何，从现在的这两个数值中已看不出这种影响。解读时请看 DML 点估计及其 HAC 标准误。保留证伪检验这一列只是为了记录完整，在此并不能提供证据。

# %%
# 面板中每个合约位置占一行，因此同一品种在同一交易日最多出现三次，carry_pct 的值相同。如果不先去重就按行取滞后值，每个交易日对应 ~2.78 行，测出的持续时间就会被拉长到原来的这一倍数。证伪检验置换的区块以交易日计数，run_dml_analysis 要求每个品种内的时间戳严格递增，因此比较区块长度与持续性时，两者都必须以交易日为单位。
carry = (
    pl.read_parquet(get_case_study_dir(CASE_STUDY) / "features" / "financial.parquet")
    .select(["product", "timestamp", "carry_pct"])
    .drop_nulls()
    .unique(subset=["product", "timestamp"])
    .sort(["product", "timestamp"])
)
autocorr = []
for lag in (1, 5, 21, 63):
    paired = (
        carry.with_columns(pl.col("carry_pct").shift(lag).over("product").alias("lagged"))
        .drop_nulls()
        .with_columns(
            (pl.col("carry_pct") - pl.col("carry_pct").mean().over("product")).alias("x"),
            (pl.col("lagged") - pl.col("lagged").mean().over("product")).alias("y"),
        )
    )
    rho = (paired["x"] * paired["y"]).sum() / (
        ((paired["x"] ** 2).sum() * (paired["y"] ** 2).sum()) ** 0.5
    )
    autocorr.append({"lag": lag, "autocorrelation": rho, "n_pairs": paired.height})
carry_persistence = pl.DataFrame(autocorr)
half_life = np.log(0.5) / np.log(carry_persistence["autocorrelation"][0])
# 显示文字：carry_pct 的品种内汇总自相关，根据滞后 1 期自相关推算的 AR(1) 半衰期为 `{half_life:.1f}` 个交易日
print(
    f"carry_pct within-product pooled autocorrelation, "
    f"AR(1) half-life {half_life:.1f} sessions from lag 1"
)
carry_persistence

# %%
causal_rows = []
for label in ALL_LABELS:
    result = CausalResult.one(study, label=label, execution_tier=EXECUTION_TIER)
    if not result.complete:
        raise RuntimeError(f"causal result for {label} is incomplete")
    causal_rows.append({"label": label, "causal_hash": result.hash, **result.metrics})
causal = pl.DataFrame(causal_rows).sort("label")

# %% tags=["results"]
causal

# %% [markdown]
# <a id="what-proceeds-to-backtesting"></a>
#
# ## 哪些预测进入回测
#
# 所有完整的预测记录都会进入回测。下一个笔记本将选取的 Polars 行直接传给共享回测函数，按品种发布交易决策，并记录合约、移仓、价格和预测的来源与处理过程。筛选配置所用的统计量是验证回测的夏普比率，预测检查点也是配置标识的一部分。
