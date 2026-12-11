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
# <a id="what-the-fitted-models-can-and-cannot-tell-you-about-funding"></a>
#
# # 关于资金费，拟合后的模型能说明什么，又不能说明什么
#
# 笔记本 06 至 11 各自拟合了一个模型族，并发布了相应的验证集预测。本笔记本把这些预测放在一起考察，看看它们支持哪些结论，以及同样重要的一个问题：哪些结论超出了它们能支持的范围。
#
# **这里用到三个指标，但没有一个用于筛选。**
#
# **信息系数**的计算方法是，在每个结算时点求预测值与后续收益率之间的秩相关系数，再对所有结算时点取平均。它衡量模型是否正确排列了各永续合约的收益率高低，却不反映收益率的差距。两个模型如果排序都完全正确，即使一个模型中首尾合约的收益率只差一个基点，另一个相差一个百分点，得分也相同。
#
# **AUC** 适用于两个方向标签，不用于收益率。随机抽取一个随后上涨的结算样本和一个随后未上涨的结算样本，AUC 就是模型给前者打分更高的概率。二分之一相当于抛硬币。AUC 衡量的也是排序，无法反映概率校准得如何。即使模型给出的概率都接近二分之一，只要顺序正确，AUC 就会很高。
#
# **对数损失**是这三个指标中按概率值本身评价预测的指标。方向判断错误时，它对信心十足的预测施加的惩罚远大于对把握不大的预测。因此，如果模型排序更准，却也变得过于自信，AUC 可以提高，对数损失却会恶化。
#
# **为什么这三个指标都不能用来选择策略。** 每个指标都只在信号实际获得评分的结算时点单独衡量信号，此时还没有确定头寸规模、结算永续合约的资金费或支付任何成本。计入资金费和换手成本后，IC 最高的模型可能输给排名较低的模型。在本案例中，落败还可能有一个永续合约特有的原因：资金费由结算时持有相应头寸的一方支付，因此频繁反转的信号会反复产生资金费支出。选择因此从 [`13_backtest`](13_backtest.ipynb) 开始，在该笔记本及后续阶段以验证集回测的夏普比率为依据。这里的数字用于了解已拟合模型的表现。
#
# **每个检查点都单独保留一行。** 深度学习模型族每隔 25 个训练轮次保存一次权重，因此每种配置在这里对应八个可评分的模型，而非一个。我们保留所有检查点，不为每种配置只取最优值。如果选出各模型族表现最好的训练轮次再做比较，就等于看过答案才做选择，而读者无法事先选定在验证集上胜出的轮次。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说出 IC、AUC 和对数损失各自衡量什么，并举出一个在某项指标上表现好、在另一项上表现差的模型。
# - 解释为什么排序指标无法决定交易配置，以及永续合约资金费的哪一项特性会进一步拉大排序表现与交易表现之间的差距。
# - 解读保留了所有检查点的分布，并说明为什么每个模型族只取最优值会高估保存检查点次数最多的模型族。
# - 说明为什么要在这些表格之外单独报告因果效应估计值。
#
# **本书参考章节：** 第 11 至 19 章，模型比较与诊断。
#
# **前置条件：** [`06_linear`](06_linear.ipynb) 至 [`10_dl_tcn`](10_dl_tcn.ipynb) 的完整标准输出，以及 [`11_causal_dml`](11_causal_dml.ipynb) 的因果分析结果。
#
# **写入内容：** 不向注册表写入任何内容。本笔记本只读取各模型笔记本已发布的结果。下文每张表都描述已有记录，这里做出的任何决定都不会传递到其他环节。

# %%
import os

import plotly.express as px
import polars as pl
from IPython.display import Markdown

from case_studies.crypto_perps_funding.research_workflow import (
    OFFICIAL_POPULATION,
    open_study,
    plan_official_models,
)
from case_studies.research import CausalResult, OfficialPopulation, superseded_members
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")

# %% [markdown]
# <a id="1-assemble-the-complete-predictive-catalog"></a>
#
# ## 1. 汇总完整的预测模型目录
#
# 用不完整的目录做诊断比不做诊断更糟，因为从结果的外观看不出目录是否完整。如果缺少某个模型族的检查点，下文所有跨模型族比较所涵盖的模型集合都会悄然改变，结果表中却没有任何提示。因此，首先要汇总目录并检查其完整性，只有通过检查，分析才会开始。

# %% tags=["results"]
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
catalog = study.predictions.table(include_preview=EXECUTION_TIER == "preview").filter(
    (pl.col("identity_status") == "current")
    & (pl.col("execution_tier") == EXECUTION_TIER)
    & (pl.col("split") == "validation")
    & pl.col("complete")
)
# `identity_status` 标明写入该行时使用的数据模式版本，不能据此判断生成这条记录的笔记本目前发布的是哪一代结果。模型笔记本重新拟合后，被替换的那一代结果仍留在注册表中：记录依然完整，而这一列所指的模式版本没有变化，记录因此仍标为当前版本。所以上面的筛选也会把已退役的预测集带入分析。要识别这些预测集，需要追溯模型总体的更替记录。`superseded_members` 读取这份记录，使分析所用的目录与冻结的模型总体涵盖同一组模型。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))

if catalog.is_empty() or catalog["prediction_hash"].n_unique() != catalog.height:
    raise RuntimeError("the canonical model catalog is empty or has duplicate identities")

# %% [markdown]
# 标准分析还会重建全部请求所对应的模型总体。两组哈希值必须完全相同，因此只要缺少检查点、多出检查点，或某个检查点的解析结果不同，就会在诊断开始前触发错误并中止分析。

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    population = OfficialPopulation.one(study, name=OFFICIAL_POPULATION)
    population.require_complete()
    declared_hashes = set(plan_official_models(study).expected_prediction_hashes)
    frozen_hashes = set(population.members)
    if frozen_hashes != declared_hashes:
        raise RuntimeError("the frozen model population differs from the declared requests")
    if set(catalog["prediction_hash"]) != frozen_hashes:
        raise RuntimeError("the canonical model catalog differs from the declared population")

# %% tags=["results"]
catalog.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "ic_mean",
    "auc_roc",
    "log_loss",
).sort("label", "family", "config_name", "checkpoint_value")

# %% [markdown]
# <a id="2-diagnostic-summaries"></a>
#
# ## 2. 诊断汇总
#
# 这些表描述已登记的验证集预测。每个检查点都单独保留，也不会因对键取交集而剔除只在部分模型中出现的键。所有不完整的记录都已在分析前被拒绝。
#
# 这两个条件各有作用。**不合并检查点**意味着每种深度学习配置都展示八个模型各自的得分，而不是事后选出的一个数字。你看到的是各模型族的得分分布，而非排行榜。**不对键取交集**意味着每行都在其所属验证折指定的结算时点上评分，不要求这些时点恰好为所有模型族共有。取交集会让数值看起来更具可比性，却悄然改变每个数值所依据的样本。永续合约会在历史样本期内上市或退市，因此在这样的非平衡面板中，交集可能比任何单个模型族的覆盖范围都小得多。
#
# 应将这些结果理解为对已拟合模型的描述。这里得分低的模型族仍可能在回测中胜出。得分高的模型族也可能在回测中落败，因为按其反复变向的信号持仓，可能需要在多个结算时点支付资金费。

# %% tags=["results"]
diagnostics = catalog.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "n_folds",
    "ic_mean",
    "ic_std",
    "auc_roc",
    "log_loss",
).sort("label", "family", "config_name", "checkpoint_value")
diagnostics

# %% [markdown]
# 下图的分布保留了所有检查点。因此，一个模型族配置的检查点越多，图上显示的点就越多，而不会在合并后的排名中获得额外权重。

# %% tags=["results"]
ic_points = catalog.filter(pl.col("ic_mean").is_not_null()).sort(
    "label", "family", "config_name", "checkpoint_value"
)
fig = px.strip(
    ic_points,
    x="ic_mean",
    y="label",
    color="family",
    hover_data=["config_name", "checkpoint_kind", "checkpoint_value"],
    title="Validation IC for every complete model checkpoint",
    labels={"ic_mean": "Mean validation rank IC", "label": "Prediction target"},
    color_discrete_sequence=ml4t_palette(5, categorical=True),
)
fig.add_vline(x=0, line_width=1, line_color=COLORS["neutral"])
# 显示文字：模型族
fig.update_layout(legend_title_text="Model family")
# 显示文字：水平条带图中，每个点代表一个完整的模型检查点，按预测目标分组，以颜色区分模型族。零点处的竖线将验证集上为正和为负的秩相关系数分开。
show_plotly_with_alt(
    fig,
    "Horizontal strip plot with one point per complete model checkpoint, grouped by prediction "
    "target and colored by model family. A vertical zero line separates positive and negative "
    "validation rank correlations.",
)

# %% [markdown]
# <a id="the-causal-estimate-reported-beside-the-diagnostics-and-not-among-them"></a>
#
# ## 因果效应估计值在诊断表之外单独报告
#
# [`11_causal_dml`](11_causal_dml.ipynb) 给出的双重机器学习估计值，回答的问题与上述各项指标都不同。那些指标问的是：对于未用于训练的永续合约，模型排序有多准？因果估计问的是：如果保持混杂因素不变，改变处理变量，收益率会怎样变化？这讨论的是干预的影响，而非排序的好坏。
#
# 两者在任何一个方向上都不能相互换算。IC 高的模型发现了具有预测力的信号，它可能反映某种因果效应，也可能只是该效应的代理，甚至可能只是完全没有因果含义的规律。即使估计出的效应很大，因果效应也得到了充分识别，其预测能力仍未必强，因为资金费的大部分变动并非来自处理变量。把两者列在同一张表中，恰恰容易诱使人做这种换算，因此这里单独报告因果效应估计值及其不确定性。
#
# `refutation_p` 用于安慰剂检验，而非常规显著性检验。它考察打乱处理变量后，多大比例的情况下会出现这么大的估计值。按接口约定，该值可以为空；如果某次运行没有得出判定，就如实报告为无判定。

# %% tags=["results"]
causal = CausalResult.one(study, label="fwd_ret_8h", execution_tier=EXECUTION_TIER)
if not causal.complete:
    raise RuntimeError("causal result is incomplete")
causal_summary = pl.DataFrame(
    {
        "causal_hash": [causal.hash],
        "n_obs": [causal.metrics["n_obs"]],
        "effect": [causal.metrics["dml_effect"]],
        "hac_standard_error": [causal.metrics["dml_se_hac"]],
        "refutation_p": [causal.metrics["refutation_p"]],
    }
)
causal_summary

# %% tags=["results"]
# 按接口约定（`case_studies/utils/causal.py`），refutation_p 可以为空，因此遇到空值时直接报告为缺失，不对其做数值格式化。一次运行的证伪检验如果未能给出经验 p 值，结果的说服力就较弱。明确说明这一点，比省略这句话或导致渲染失败更有用。
#
# `refutation_n_successful` 是计算 p 值时实际用作分母的次数，不是请求的次数，因为 `empirical_permutation_p` 会丢弃第二阶段返回 NaN 的安慰剂试验。该列是在一次数据迁移中添加的，因此在此之前写入的行在该列取值为 None。遇到这种情况，`CausalResult.open` 不会发布 `refutation_class`，以免仅凭 p 值分类。本次运行就是这样一条记录。
_refutation = causal.metrics["refutation_p"]
_n_successful = causal.metrics["refutation_n_successful"]
_refutation_class = causal.metrics["refutation_class"]
_n_placebo = causal.spec["computation"]["refutation"]["n_placebo"]
_floor = 1.0 / (_n_placebo + 1)
if _refutation is None:
    _refutation_text = "No temporal refutation p-value was registered for this estimate."
elif _refutation <= _floor:
    # 即使缺少该列，p 值达到下限也足以确定分母。p 值为 (1 + exceedances) / (1 + successful)，其中分子至少为一，且 successful <= requested。因此，只有当请求的所有安慰剂试验都成功，且没有一次的结果达到或超过观测效应的极端程度时，才可能有 p <= 1/(requested + 1)。所以，这个分支无需读回成功次数和超越次数，就能报告两者。
    #
    # 达到下限并不能证明真实的置换尾概率至多为 1/(n+1)。该概率由所有置换决定，而这里只从中抽取了 n 次。样本中没有出现超越，只能说明这个样本的情况，不能据此给出总体的界限。
    _refutation_text = (
        f"The temporal refutation p-value is **{_refutation:.3f}**, the smallest value "
        f"{_n_placebo} permutations can produce: every placebo fit succeeded and none was "
        f"as extreme as the observed effect. This is the Monte Carlo estimate sitting at "
        f"its resolution floor of 1/{_n_placebo + 1}, not a bound on the permutation tail "
        f"probability itself - resolving that finer needs more permutations, not a smaller "
        f"reported number."
    )
    # 即使 p 值达到下限，也未必足以拒绝原假设。抽样次数少于 20 时，下限本身就高于 5 %。因此，即使本次运行的结果已达到置换次数所允许的最极端程度，检验仍然不可能拒绝原假设。必须明确给出这一判定，不能只说让人宽心的前半句。
    if _refutation_class == "Underpowered":
        _refutation_text += (
            f" Even so, the registered verdict is **Underpowered**: with {_n_placebo} "
            "permutations the floor is above 5 %, so no outcome of this test could have "
            "rejected."
        )
elif _n_successful is None:
    # 当 p 值高于下限时，分母会影响判定，却无法反推。因此这里不指定成功次数，也不发布通过或未通过的判定。注册表正是出于这个原因没有给出判定。
    _refutation_text = (
        f"The temporal refutation p-value is **{_refutation:.3f}**, a Monte Carlo estimate "
        f"over at most the {_n_placebo} requested permutations. How many of them actually "
        "produced a second-stage fit is not registered for this run, so the effective "
        "sample behind the estimate - and with it whether the draws could have rejected at "
        "all - cannot be read back, and no pass/fail verdict is published."
    )
else:
    _refutation_text = (
        f"The temporal refutation p-value is **{_refutation:.3f}**, a Monte Carlo estimate "
        f"over the **{_n_successful}** of {_n_placebo} requested permutations whose second "
        f"stage produced a fit, and no finer than that sample supports. The registered "
        f"verdict is **{_refutation_class}**"
        + (
            " - too few successful draws to reject at 5 % whatever the data showed. "
            if _refutation_class == "Underpowered"
            else ". "
        )
    )

_effect = causal.metrics["dml_effect"]
_se = causal.metrics["dml_se_hac"]
_t = _effect / _se if _se else float("nan")
# 区块长度和带宽按不同的规则确定，而读者需要解读的比值依赖于后者。带宽并非由 statsmodels 指定：对于 `HAC` 和 `hac-groupsum`，它都要求显式指定 `maxlags`，不提供默认值。取决策时点数的立方根是本仓库自己的后备规则。由于没有传入 `hac_maxlags`，`case_studies/utils/causal.py` 中的 `manual_dml_timeseries` 会采用这条规则，再将带宽提高到至少 `horizon - 1`（`run_dml_analysis` 只发出警告并转发参数）。实际采用的带宽没有登记：`causal_runs` 既不存储 `hac_maxlags`，也不存储 `n_periods`。因此，笔记本说明的是计算规则，而不给出无法读回的数值。
#
# 具体措辞由两个窗口长度决定，不能仅凭 `block_size_basis` 判断。表示依据的字符串不足以区分各种情形：`block_size = max(horizon_steps, treatment_window_steps or 1)`，而依据是按相等关系确定的。因此，`label_horizon` 既可能表示未声明窗口，也可能表示声明的窗口短于标签期限；`treatment_window` 则包括两者相等的情形，此时带宽已经覆盖整个区块，至多相差一个滞后期。只有 `treatment_window_steps > label_horizon_steps` 才属于注意事项所说的情形。
_refutation_spec = causal.spec["computation"]["refutation"]
_block = _refutation_spec["block_size"]
_window_steps = _refutation_spec["treatment_window_steps"]
_horizon_steps = _refutation_spec["label_horizon_steps"]
_n_timestamps = causal.spec["computation"]["analysis_population"]["n_timestamps"]
if _window_steps is not None and _window_steps > _horizon_steps:
    _bandwidth_text = (
        f"One caveat on the ratio: the placebo block spans **{_block}** bars of treatment "
        "persistence, and the standard error behind this ratio is not sized by the same "
        "quantity. Its HAC bandwidth is `max(label horizon - 1, cube root of the "
        f"decision-time count)`, whose horizon term is {_horizon_steps - 1} on this run. "
        "Neither term refers to the treatment, so whether the bandwidth happens to reach "
        "across the block is incidental, and its realized value is not registered. "
        "`causal_runs` stores no `hac_maxlags`, and the count the cube root is taken over is "
        "not the one in the spec: the bandwidth counts decision times that survive "
        "cross-fitting, while the registered "
        f"`analysis_population.n_timestamps` of {_n_timestamps} counts the whole analysis "
        "frame, including the first walk-forward block, which yields no out-of-fold "
        "residuals. Nor does "
        "the mismatch settle which way the standard error would move under a bandwidth that "
        "did span the block: a HAC estimate is not monotonic in its bandwidth, because the "
        "autocovariances a longer one admits can carry either sign, and the treatment's "
        "construction window is an argument for the block rather than a derivation of the "
        "right bandwidth. Read the ratio as provisional until the estimate is recomputed "
        "across a range of defensible bandwidths. "
    )
else:
    _bandwidth_text = (
        f"The placebo block spans **{_block}** bars, sized by the label horizon, which is at "
        "least as long as any construction window declared for the treatment"
        + (" - none is declared here. " if _window_steps is None else f" ({_window_steps}). ")
        + "So the block does not exceed the label horizon, and the standard error's "
        "bandwidth covers it to within a lag rather than falling short of it. "
    )
# 显示文字：已登记的 DML 估计值为 **`{_effect:+.4g}`**，HAC 标准误为 **`{_se:.4g}`**，两者之比为 **`{_t:.2f}`**。`{_refutation_text}` 这两项结果应结合起来解读：安慰剂检验考察估计程序是否会从置换后的处理变量中造出这样的效应，标准误则用于判断该效应能否与零区分开来。通过前一项却未通过后一项，不能作为存在因果效应的证据。`{_bandwidth_text}`这一结果描述的是预先声明的因果估计目标，不用于对预测模型或交易策略排序。
Markdown(
    f"The registered DML estimate is **{_effect:+.4g}** with "
    f"a HAC standard error of **{_se:.4g}**, a ratio of **{_t:.2f}**. {_refutation_text} "
    "Read the two together: the placebo test asks whether the estimation procedure "
    "manufactures this effect out of permuted treatment, and the standard error asks "
    "whether the effect is separable from zero at all. Surviving the first while failing "
    "the second is not evidence of a causal effect. "
    f"{_bandwidth_text}"
    "This result describes the declared causal estimand and does not rank predictive models "
    "or trading strategies."
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **先检查完整性，再解读结果。** 如果目录缺少某个模型族的检查点，据此算出的诊断结果在形式上与基于完整目录的结果毫无区别。因此，检查一旦失败就会报错并中止分析，而不仅是发出警告。
# - **这三个指标描述预测表现，都不用于筛选。** IC 和 AUC 都衡量排序，前者不反映收益率差距，后者不反映概率校准。对数损失按概率值本身评价预测，其变化方向可能与 AUC 相反。[`13_backtest`](13_backtest.ipynb) 依据验证集回测的夏普比率做选择。
# - **对于永续合约，排序表现与夏普比率之间的差距有一个具体原因。** 资金费由结算时持有相应头寸的一方支付，因此频繁反转的信号会反复产生资金费支出。排序指标本身从不持仓，自然反映不出这一点。
# - **每个检查点都单独保留一行，因此检查点越多，图上的点就越多，权重并不会更大。** 如果每种配置只保留最优值，就会高估保存检查点最频繁的模型族，相当于把多次取样的最高分当作单个模型的得分来报告。
# - **因果效应估计值在这些表格之外单独报告，不能换算成表中的指标。** 高 IC 可能来自某种因果效应、该效应的代理，或毫无因果含义的规律。得到充分识别的效应也未必具有预测力，因为资金费的大部分变动并非来自处理变量。把两者列在同一张表中，容易诱使人做双方都不支持的换算。
# - **这里的所有结果都取决于最终确定的特征、标签、合约范围和验证期**，因果效应估计值还取决于已声明的有关可观测混杂因素的假设。本案例的历史数据只支持两个验证折，下文的每项比较都以这两个折为基础。
