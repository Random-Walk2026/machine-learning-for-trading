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
# <a id="etf-momentum-a-causal-estimate-not-a-forecast"></a>
#
# # ETF 动量：估计因果效应
#
# 从 [`06_linear`](06_linear.ipynb) 到 [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb)，所有模型都在回答同一个问题：给定某只基金今天的特征，它未来的收益会是多少？本篇的问题不同。跳过最近一个月的动量 `skip_recent_6_1`，是特征矩阵中的一列，衡量剔除最近一个月后的六个月收益。**如果两只基金在其他方面完全相同，只在这一列上有差别，它们接下来 21 天的收益会相差多少？**
#
# 预测模型不直接估计这种效应。动量会随波动率以及市场风险偏好周期变动，未来收益同样如此。仅用动量回归收益，会将这些影响都吸收到动量系数中。双重机器学习把它们分开：用灵活模型根据混杂变量预测收益，另用模型根据同样的混杂变量预测处理变量，再从两者均无法解释的部分估计效应。剩下的是这些混杂变量不能解释的动量与收益关系。
#
# **混杂变量在 `config/setup.yaml` 中预先声明**：21 日和 126 日已实现波动率、市场状态指标、收益率曲线斜率。每一个都影响处理变量与结果，因此作为混杂变量，而非仅为控制而加入。
#
# **学习目标**
#
# - 说明因果估计目标给规格增加了哪些预测目标没有的要求。
# - 在拟合前，从解析后的计算标识读出分析总体、时间划分与证伪设计。
# - 对照 Driscoll–Kraay 标准误与分块置换 p 值，在二者不一致时解释应如何取舍。
# - 解释为何因果记录须与所有预测集分开登记，并且不参与选择。
#
# **书中对应内容**：第 15 章第 15.6 节（跨数据集的因果证据）。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 提供处理变量及混杂变量，[`04_model_based_features`](04_model_based_features.ipynb) 提供面板的其余部分，[`05_evaluation`](05_evaluation.ipynb) 定义本分析不得越过的留出期边界。
#
# **写入内容**：在 `causal_runs` 中为主标签写入一条记录，包含效应估计、Driscoll–Kraay 标准误、朴素参照及证伪检验的 p 值。记录的哈希标识由估计目标、分析总体和证伪设计推导。[`13_model_analysis`](13_model_analysis.ipynb) 把该行作为因果证据读取，排除在预测比较之外。**本篇不选模型**：[`14_backtest`](14_backtest.ipynb) 按验证期回测夏普比率筛选，因果估计不属于候选项。

# %% [markdown]
# <a id="identifying-assumptions"></a>
#
# ## 识别假设
#
# DML 在三项假设下估计因果效应，本篇没有直接检验其中任何一项：
#
# 1. **条件可忽略性**：处理与结果之间的每条后门路径都被声明的混杂变量阻断，没有未观测的第三个因素同时驱动两者。
# 2. **重叠性**：给定混杂变量的取值，每只基金都有可能处于所研究的任一处理水平。
# 3. **稳定单元处理值假设（SUTVA）**：某只基金的动量不会改变另一只基金的收益。
#
# 第 4 节的证伪检验为估计器提供间接证据，但不能验证这些假设。它询问的是，破坏处理变量的时间顺序后，原估计还能否成立。虚假效应往往经不起这种扰动，但通过检验也不等于识别假设成立。
#
# **研究设计局限。** 这项稳定性分析基于固定的 ETF 研究标的和已生成的特征面板。`regime` 与 `yield_curve_slope` 使用最终版 FRED 数值，而非各历史时点的发布版本，特征时间戳按原记录处理。本分析不主张这些宏观观测一定在当日收盘时便已可得，结论只适用于这份回溯构建的面板。

# %%
# 中文说明
# 解析、估计并登记 ETF 的因果 DML 规格。
"""Resolve, estimate and register the ETF causal DML specification."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import ExecutionTier, causal_supersedes, open_study, primary_label
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
RANDOM_SEED = 42
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
# 显式声明执行层级。以前根据是否设置数据缩减参数推断层级，曾导致精简运行把数据写入案例正式产物。还必须设置 WORKSPACE，为预览提供独立写入位置。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 提升因果执行器的语义版本会改变本笔记本的因果标识，登记系统会拒绝为同一标签写入第二个当前标识。这里指定需要停用的旧标识：采用 126 长度分块的拟合，其证伪 p 值根据安慰剂的原始效应计算，而非根据 t 统计量计算。第 2 节解释这一比较以及为何分块长度是另一个问题。
# 该哈希写在已提交的源码中，并不适用于读者自己的登记库，因为其被 Git 忽略的 `run_log/` 完全没有因果记录。`causal_supersedes` 会根据手边的登记系统解析该哈希，没有要停用的记录时就不传入，因此同一声明可以兼容两种场景。运行时临时覆盖无法实现这一点：溯源检查要求实际执行的是已提交、无本地修改的笔记本，因此只在运行时覆盖的值不会进入溯源记录。
# 本轮停用的记录如下：分块置换证伪改为比较 HAC t 统计量，因而 CAUSAL_RUNNER_VERSION 改变，所有因果标识也随之变化。这里点名的行，其 p 值基于分布被压缩的安慰剂效应计算。本轮替代旧结果，因为变的是统计量的定义，旧结果并非算术错误。各标签的当前正式标识从相应登记库中读取于 2026-09-10。
SUPERSEDES_CAUSAL: str = "aa9ef9f7264a"

# %% [markdown]
# <a id="1-declaring-the-request"></a>
#
# ## 1. 声明请求
#
# 本单元不编写估计目标的具体定义。处理变量、混杂变量和方法来自 `config/setup.yaml`，折数、安慰剂重复次数和随机种子来自共享的 `causal_dml` 配置。本单元声明的是要估计处理变量对哪个标签的效应，以及在哪个执行层级运行。
#
# 折数、样本数、标的数或安慰剂重复次数的上限只要有一项非零，该运行就属于**预览**。这种精简运行将结果写入用后即弃的工作区，不纳入正式证据。正式运行不得带有任何此类限制，预览运行则必须明确声明每一项限制。如果预览缺少 `max_samples`，就会解析整个总体，有违设置预览层级的目的。

# %%
set_global_seeds(RANDOM_SEED)

tier = ExecutionTier(EXECUTION_TIER)
study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)
label = LABEL or primary_label(study)

REDUCTION_PARAMETERS = {
    "max_symbols": MAX_SYMBOLS or None,
    "n_folds": CV_FOLDS or None,
    "max_samples": MAX_SAMPLES or None,
    "n_placebo": N_PLACEBO or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare its reductions")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")

request = study.causal(
    method="dml",
    label=label,
    config_name="dml",
    execution_tier=tier,
    preview_reductions=reductions,
    overrides={},
    supersedes=causal_supersedes(
        study, SUPERSEDES_CAUSAL, label, labels=[label], execution_tier=tier.value
    ),
)
# 显示文字：`{CASE_STUDY_ID}`：对 `{label}` 进行因果 DML 估计，层级 `{tier.value}`
print(f"{CASE_STUDY_ID}: causal DML on {label}, tier {tier.value}")

# %% [markdown]
# <a id="2-what-resolving-the-request-settles"></a>
#
# ## 2. 解析请求会确定什么
#
# **解析**会查明声明中未确定的细节：加载标签及特征产物，核对处理变量和每个混杂变量是否存在，根据面板自身的实际观测频率计算各折边界和隔离期，确定估计覆盖的确切基金—日期对。该步骤不拟合模型，读者可以在支付训练成本之前检查所有内容。
#
# 值得查看三方面：
#
# - **估计目标。** 结果变量、处理变量、混杂变量、结果的收益期限，以及 `holdout_endpoint_cutoff`，即结果能在留出期开始前完全实现的最后一个决策日期。之后的行全部丢弃。截止点须**按基金**用其实际观测数计算。若简单倒推日历时间，每周五个交易日时，21 个日历日仅约十五个交易日，会让末尾保留行的收益延伸至留出期。
# - **时间控制。** 交叉拟合以完整决策时间戳分组，不逐行切割，因此同日记录不会跨越折边界，可保留完整截面。隔离期至少覆盖结果期限，防止训练折包含某一验证行仍在实现的收益。
# - **证伪设计。** 安慰剂在**每只基金内置换连续的块**，保留处理变量的一部分序列依赖。保留多少取决于块的长度，表后的下一小节会详述。它决定零假设下的分布是否具有读者所期待的含义。
#
# 上述内容全部进入哈希标识。改变总体、隔离期或安慰剂设计所得到的估计会另行登记，与本次结果并列。

# %%
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]

# 显示文字：结果变量：`{estimand['outcome']}`，期限 `{estimand['outcome_horizon']}`
print(f"Outcome:     {estimand['outcome']} over {estimand['outcome_horizon']}")
print(f"Treatment:   {estimand['treatment']}")
print(f"Confounders: {', '.join(estimand['confounders'])}")
# 显示文字：最后一个合资格的决策日期：`{estimand['holdout_endpoint_cutoff'][:10]}`
print(f"Last admissible decision date: {estimand['holdout_endpoint_cutoff'][:10]}")
print(f"Identity:    {resolved.identity}")

# %%
_settled = pl.DataFrame(
    {
        "field": [
            "cross_fitting_folds",
            "embargo_periods",
            "fold_unit",
            "observation_cadence",
            "placebo_method",
            "placebo_block_size",
            "placebo_block_basis",
            "label_buffer_steps",
            "treatment_window_steps",
            "placebo_draws",
            "analysis_rows",
            "analysis_timestamps",
            "analysis_key_digest",
        ],
        "value": [
            str(computation["cv"]["n_folds"]),
            str(computation["cv"]["embargo_periods"]),
            computation["cv"]["fold_unit"],
            computation["refutation"]["observation_cadence"],
            computation["refutation"]["method"],
            str(computation["refutation"]["block_size"]),
            computation["refutation"]["block_size_basis"],
            str(computation["refutation"]["label_buffer_steps"]),
            str(computation["refutation"]["treatment_window_steps"]),
            str(computation["refutation"]["n_placebo"]),
            f"{computation['analysis_population']['n_rows']:,}",
            f"{computation['analysis_population']['n_timestamps']:,}",
            computation["analysis_population"]["key_digest"],
        ],
    }
)
# 完整显示所有行与每个值。Polars 会省略超过十行的数据表中部，而块大小及决定它的尺度恰好位于中部；超过默认宽度的值也会被截断，包括安慰剂方法名称。
with pl.Config(tbl_rows=_settled.height, fmt_str_lengths=60):
    print(_settled)

# %% [markdown]
# <a id="what-the-block-size-has-to-cover"></a>
#
# ### 块长必须覆盖什么
#
# 分块置换能保留块长所覆盖的序列依赖。这里的依赖有两个来源。首先是标签重叠：相邻两行的 21 日远期收益共享 21 天中的 20 天，`label_buffer_steps` 衡量的就是这一尺度。处理变量也有重叠，而且重叠程度大得多：`skip_recent_6_1` 的计算式为 `close.shift(21) / close.shift(126) - 1`，用到的最早价格在 126 个交易日前，因此相隔一个月的两个处理值远非独立。
#
# 块长取两个尺度中的较长者，`placebo_block_basis` 指明究竟是哪个尺度决定了块长。这个字段有实际含义：即使块长数值相同，两种选取依据对零假设下保留了什么依赖也有不同含义。只看数值无法区分二者。
#
# **块长足以覆盖处理变量的构造窗口时，并非每一行都能参与置换。** 如果一只基金的历史数据中某段区间短到容不下两个块，就没有可供交换的位置。这些行会保持观测值，在零假设下不产生变异。这样得到的安慰剂分布比原本更窄，其影响偏向*保守*：p 值偏向 1，而非 0。只要冻结行的占比大于零，运行就会发出警告并报告该占比。这是采用较长分块的代价，而偏差的方向可以接受：证伪检验过少拒绝零假设，会削弱结论的力度，却不会因此得出虚假的证伪结论。
#
# **两代之前登记的一项估计采用了两个尺度中的较短者。** 处理变量的构造窗口长达 126 个观测期，那次估计却按每块 21 条观测置换处理变量，近乎把一列具有很强序列依赖的值当作独立观测来打乱。这使安慰剂分布变窄，经验 p 值所显示的证伪力度超出了证据所能支持的程度。那次拟合对所声明的块长有效，问题出在块长的选择，因此该估计被停用，而未作订正。停用它的是本次运行所替代的上一代运行。
#
# **上文的 `SUPERSEDES_CAUSAL` 指的就是那个后继版本**，即块长为 126 的拟合。本次运行停用它另有原因：上一代证伪检验直接比较原始效应值，本次改为比较 HAC t 统计量。分块置换解除了处理变量与控制变量的关联，其残差因而保留了处理变量几乎全部的方差，而该方差正是第二阶段效应估计的分母。每次计算安慰剂效应所用的分母都大于计算观测效应所用的分母，因而安慰剂效应的分布被压窄，使证伪检验更容易显示为通过。第 4 节解读当前诊断结果时，需要记住前两代的零假设分布都过窄，但原因各不相同。

# %% [markdown]
# <a id="3-estimating-and-registering"></a>
#
# ## 3. 估计并登记
#
# `run()` 使用上述交叉拟合和隔离期训练两个辅助模型，从残差估计效应、进行安慰剂抽样，并登记一行——**只有在**拟合返回有限的效应与标准误后才会写入。缺少处理变量、缺少混杂变量或分析总体为空，都会在任何内容写入前失败。
#
# 登记须通过解析器自身的路径。若用便捷封装写入，记录不带 `identity_version`；而 `current_causal_identities`，即 `CausalResult.one` 所解析且用于检查歧义的集合，会恰好略过这些行。这样的记录虽存在于表中，却无法被上述流程使用。本篇的那条记录在转换前就属于这种情况。
#
# **第二次运行本篇无需重新拟合。** 从输入重新推导标识后，登记系统已经保存匹配的行，直接从缓存返回。因此下文所有数字都从登记行读回，而不依赖本次拟合返回值：重跑的读者应看到同样的数字，且命中缓存的运行没有新的安慰剂抽样可展示。
#
# `SUPERSEDES_CAUSAL` 指明本次停用的因果标识。每个标签只能解析到一个当前标识，修改代码后重新拟合产生第二个标识时，登记系统会要求指明它替代哪一个。没有要停用的记录时留空；需要时，尝试写入导致的错误会列出应传入的哈希。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"the registered causal result for {label} is incomplete")
# 比较的是决定计算标识的内容。`provenance` 记录当初登记该行的提交；若比较完整规格，就等于要求自那时起没有发生过任何提交，而这与估计量本身无关。
if result.spec["computation"] != resolved.spec["computation"]:
    raise RuntimeError(f"the registered causal computation for {label} differs from the resolved")
if request.resolve().run().hash != result.hash:
    raise RuntimeError("re-resolving the same request changed its identity")

metrics = result.metrics
# 显示文字：已登记的因果标识：`{result.hash}`
print(f"Registered causal identity: {result.hash}")

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 估计结果
#
# 从已登记行中读回以下四个数字。
#
# `naive_effect` 是线性纳入混杂变量、未经正交化时的处理系数。`dml_effect` 代表同一对象，但先分别从结果和处理变量中扣除了混杂变量的灵活模型预测值。两者之差刻画调整造成的移动，`confounding_bias_pct` 将该差值除以 DML 估计值。因此，当 DML 估计接近零时，即使两项原始效应都很小，百分比也可能不稳定、超过原估计的全部幅度。解读时应看原始效应值。
#
# `dml_se_hac` 是 Driscoll–Kraay 标准误，允许同日不同基金的残差相关，也允许同一基金的残差随时间相关。这两点在此都很重要：面板中所有 ETF 都受同一市场影响，而 21 日标签重叠的构造还使相邻残差彼此依赖。普通标准误会严重偏小。

# %% tags=["results"]
summary = pl.DataFrame(
    {
        "quantity": [
            "observations",
            "naive effect",
            "DML effect",
            "Driscoll-Kraay SE",
            "t statistic",
            "p-value (Driscoll-Kraay)",
            "confounding bias %",
            "refutation p (block permutation)",
            "successful placebo draws",
            "refutation class",
        ],
        "value": [
            f"{metrics['n_obs']:,}",
            f"{metrics['naive_effect']:+.4f}",
            f"{metrics['dml_effect']:+.4f}",
            f"{metrics['dml_se_hac']:.4f}",
            f"{metrics['dml_effect'] / metrics['dml_se_hac']:+.2f}",
            f"{metrics['p_value_hac']:.4f}",
            f"{metrics['confounding_bias_pct']:+.1f}",
            "not run" if metrics["refutation_p"] is None else f"{metrics['refutation_p']:.4f}",
            str(metrics["refutation_n_successful"]),
            str(metrics["refutation_class"]),
        ],
    }
)
summary

# %% [markdown]
# <a id="the-estimate-against-zero-and-against-the-unadjusted-one"></a>
#
# ### 将估计值与零及未经调整的结果对照
#
# 区间以 Driscoll–Kraay 标准误构造，采用常规双侧百分之九十五置信水平。朴素系数仅以一个点标示，因为登记库没有可比的标准误。它用来显示调整令估计移动多远，不用于显著性检验。

# %%
effect = float(metrics["dml_effect"])
se = float(metrics["dml_se_hac"])
naive = float(metrics["naive_effect"])
low, high = effect - 1.96 * se, effect + 1.96 * se

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=[low, high],
        y=["DML", "DML"],
        mode="lines",
        line=dict(color=COLORS["blue"], width=4),
        name="95% Driscoll-Kraay interval",
    )
)
fig.add_trace(
    go.Scatter(
        x=[effect],
        y=["DML"],
        mode="markers",
        marker=dict(color=COLORS["blue"], size=12),
        name=f"DML effect ({effect:+.4f})",
    )
)
fig.add_trace(
    go.Scatter(
        x=[naive],
        y=["Naive OLS"],
        mode="markers",
        marker=dict(color=COLORS["neutral"], size=12, symbol="diamond"),
        name=f"Naive OLS ({naive:+.4f})",
    )
)
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["negative"])
# 显示文字：`{estimand['treatment']}` 对 `{estimand['outcome']}` 的效应
fig.update_xaxes(title_text=f"Effect of {estimand['treatment']} on {estimand['outcome']}")
# 显示文字：调整后效应的区间包含零
# 显示文字：调整后效应的区间不含零
fig.update_layout(
    title=(
        "The adjusted effect's interval spans zero"
        if low < 0 < high
        else "The adjusted effect's interval excludes zero"
    ),
    height=340,
    width=800,
    margin=dict(t=90),
)
# 显示文字：水平区间图展示跳过最近一个月的动量对 21 日远期收益的因果效应，以虚线标出零点。已登记结果：DML 效应 `{effect:+.4f}`，95% Driscoll–Kraay 区间从 `{low:+.4f}` 到 `{high:+.4f}`，未经调整的 OLS 系数为 `{naive:+.4f}`。
show_plotly_with_alt(
    fig,
    "Horizontal interval plot of the causal effect of skip-recent momentum on the 21-day forward "
    "return, with a dashed line at zero. Counted from the registered row: DML effect "
    f"{effect:+.4f} with a 95% Driscoll-Kraay interval from {low:+.4f} to {high:+.4f}, and the "
    f"unadjusted OLS coefficient at {naive:+.4f}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读结果时要注意什么
#
# **两项诊断在不同假设下回答同一个问题，现在也都考虑了相同的依赖结构。** Driscoll–Kraay 标准误允许同日不同基金之间的残差相关，也允许同一基金的残差随时间相关。分块置换则再现其块长足以覆盖的依赖。第 2 节的表指明了决定块长的尺度：处理变量的构造窗口长于标签期限，因此由前者决定。这个标签早先有一次估计采用了较短的尺度，导致安慰剂分布过窄、置换 p 值过小。当时两项诊断不可比，只有基于协方差估计的结果值得引用。本次的两项诊断可以比较。
#
# **估计值相对于标准误很小，说明数据不足以确定效应。** 应看表中的两个原始效应值，而非偏差百分比。调整改变了估计值，改变量本身提供了信息，但只要区间覆盖零，就无法据此判断效应的方向或大小。
#
# **这条因果记录不是候选模型，也不可能成为候选模型。** 它没有预测集，不进入任何候选集合，[`14_backtest`](14_backtest.ipynb) 也不会读到它。[`13_model_analysis`](13_model_analysis.ipynb) 将它与预测模型族并列报告，同时明确将它排除在排名之外。“哪个模型最能正确排列横截面上的基金”和“这个特征是否影响收益”是两个不同的问题，试图用同一张表同时回答两者，两个问题都答不清。
#
# **已知局限。** 上述三项识别假设无法检验，这里的证伪检验也没有检验这些假设。混杂变量集合是事先指定的。如果存在同时驱动动量和收益的未观测因素，其影响就会混入估计值，而这里的方法无法揭示它。宏观混杂变量采用最终定稿的数据，没有采用各决策时点当时可得的数据。分块置换只在块所覆盖的尺度上保留依赖，无法细化到更小的尺度。因此，它提供的是有关序列结构的证据，无法据此判断混杂变量集合是否完整。

# %% [markdown]
# **下一步**：[`13_model_analysis`](13_model_analysis.ipynb) 汇集各模型族已发布的总体，并列读取这项独立的因果证据，并说明 [`14_backtest`](14_backtest.ipynb) 按什么规则选择模型。
