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
# <a id="nasdaq-100-microstructure---order-flow-causal-dml-estimation"></a>
#
# # NASDAQ-100 微观结构 - 订单流：用 DML 估计因果效应
#
# 带符号成交量占比是否对未来 15 分钟收益率具有*因果影响*，还是说买卖价差和波动率已经足以解释观察到的价格冲击？本笔记本对 NASDAQ-100 股票按一分钟间隔取样，用双重机器学习（DML）估计 `signed_vol_share` 的效应。
#
# DML 分两个阶段将处理效应与混杂影响分离。第一阶段用同一组混杂变量分别预测结果变量和处理变量，并采用交叉拟合，使每个观测都不参与对自身的预测。第二阶段用处理变量的残差对结果变量的残差做回归。处理变量的残差衡量的是混杂变量无法解释的那部分处理变动。要作出因果判断，需要的正是这部分变动。
#
# **处理变量**是带符号成交量占比，即一根 K 线的成交量中，按 Lee-Ready 规则判定为买方发起的部分所占的比例。该规则在成交价高于当时报价中点时，将交易判定为买方发起。**混杂变量**包括 K 线收盘时的相对买卖价差，反映交易该股票的成本高低；五分钟已实现波动率，反映该股票当前的价格噪声大小；以及过去一个月的累计收益率，反映延续到这根 K 线的较慢价格漂移。
#
# **学习目标**
#
# - 说明因果估计目标为分析设定补充了哪些预测目标不包含的信息。
# - 在拟合之前，从解析得到的标识中读出分析总体、时间结构和反驳检验设计。
# - 解释为什么这个面板的隔离期和置换块长度取决于标签期限而非 K 线时长，以及误读“周期”会造成什么后果。
# - 对照参数法标准误解读置换反驳检验，并说明两者结论不一致时应采信哪一个。
# - 说明为什么因果结果要与各预测集分开登记，以及为什么它不参与任何筛选。
#
# **书中对应内容**：第 15 章第 15.6 节（跨数据集的因果证据）。
#
# **前置内容**：[`03_financial_features`](03_financial_features.ipynb) 提供处理变量和混杂变量，[`04_model_based_features`](04_model_based_features.ipynb) 提供面板的其余部分，[`05_evaluation`](05_evaluation.ipynb) 确定留出集边界，本分析只使用该边界之前的数据。
#
# **写入内容**：针对主标签，在 `causal_runs` 中写入一条记录，包含效应估计值、相应的 Newey-West 标准误、用于对照的朴素估计值和反驳检验的 p 值。该记录的哈希标识由因果估计目标、分析总体和反驳检验设计共同确定。[`13_model_analysis`](13_model_analysis.ipynb) 将这条记录作为因果证据读取，不将其纳入预测表现的比较。**这条记录不参与任何筛选**：筛选依据是 [`14_backtest`](14_backtest.ipynb) 中的验证集回测夏普比率，因果效应估计不在候选之列。

# %% [markdown]
# <a id="identifying-assumptions"></a>
#
# ## 识别假设
#
# DML 在以下三个假设下估计因果效应，本分析未检验其中任何一个：
#
# 1. **条件可忽略性**：指定的混杂变量阻断了处理变量与结果变量之间的所有后门路径。不存在同时驱动两者的未观测因素。
# 2. **重叠性**：给定各自的混杂变量取值，每只股票都有可能处于任一处理水平。
# 3. **稳定单位处理值假设（SUTVA）**：一只股票的订单流不会改变另一只股票的收益率。
#
# 第 3 节的反驳检验为评估估计量提供了间接证据，无法验证这些假设。它考察打乱处理变量的时序后，原估计结果是否依然成立。虚假的估计结果往往经不起这一检验，但即使结果依然成立，也不等于上述假设成立。

# %%
# 中文说明
# 解析 NASDAQ-100 微观结构的因果 DML 设定，估计效应并登记结果。
"""Resolve, estimate and register the NASDAQ-100 microstructure causal DML specification."""

import numpy as np
import plotly.graph_objects as go
import polars as pl

from case_studies.research import ExecutionTier, causal_supersedes, open_study, primary_label
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
RANDOM_SEED = 42
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
# 显式声明执行级别，不根据是否碰巧设置了缩减参数来推断。此前推断执行级别的做法曾让一次缩减运行把结果写入案例自身的产物目录，也就是生产路径。另一项必要设置是 WORKSPACE：预览运行只能把结果写入该工作区。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 本次运行将取代的因果标识（如有）。每个标签只能解析到一个当前有效的标识，因此，修改代码后重新拟合会产生第二个标识。在明确指定新标识取代哪一个之前，注册表会拒绝登记。本案例尚未登记任何因果运行，没有需要取代的标识，因此声明留空。首次重新拟合时，错误信息会指出应在此处填入的哈希值。`causal_supersedes` 会在当前注册表中解析该标识；如果没有需要取代的记录，就不传入标识。因此，即使读者本地由 Git 忽略的 `run_log/` 中没有任何因果记录，同一项声明也适用。
SUPERSEDES_CAUSAL: str = ""

# %% [markdown]
# <a id="1-declaring-the-request"></a>
#
# ## 1. 声明请求
#
# 这里不指定因果估计目标。处理变量、混杂变量和方法来自 `config/setup.yaml`，折数、安慰剂抽样次数和随机种子来自共享的 `causal_dml` 配置。本单元格声明的是要估计处理对哪个标签的效应，以及采用哪个执行级别。
#
# 折数、样本数、股票数或安慰剂抽样次数的上限只要有一项非零，就属于**预览运行**：它以缩减规模运行，结果写入临时工作区，不计入正式证据。正式运行不允许带有这些上限，预览运行则必须逐项声明；否则，缺少 `max_samples` 的预览请求会解析出完整总体，与设置预览级别的目的相悖。
#
# **正式运行不设上限，在这个面板上，区别全在于此。**改造之前，本笔记本自行构建设定，并手动应用 `case_studies/config/dml/dml.yaml` 中的 `max_samples: 50000` 上限。这大约相当于 115 只股票一个交易日的一分钟面板数据。`resolve_causal_request` 有意忽略该配置项，因此下面的正式估计使用所有符合条件的行。与早期任何手动设限的结果相比，预计差异会超出舍入误差：在 `sp500_equity_option_analytics` 上，同样是取消上限，用于拟合的数据就从 37,240 行增至 376,871 行，点估计也变了号。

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
# 显示文字：`{CASE_STUDY_ID}`：对 `{label}` 进行因果 DML 估计，执行级别为 `{tier.value}`
print(f"{CASE_STUDY_ID}: causal DML on {label}, tier {tier.value}")

# %% [markdown]
# <a id="2-what-resolving-the-request-settles"></a>
#
# ## 2. 解析请求会确定哪些内容
#
# **解析**会确定声明中尚未指定的全部内容：加载标签和特征数据，检查处理变量及每个混杂变量是否齐全，根据面板的实际观测间隔计算各折边界和隔离期，并准确确定哪些股票代码与时间戳的组合会纳入估计。解析不进行拟合，因此在付出拟合成本之前就能查看所有这些内容。
#
# 其中有三项值得关注。在这个面板上，前两项正是本笔记本的核心问题。
#
# - **观测间隔以实测为准。** `observation_cadence` 取自数据中观测点之间的实际间隔，这里是一分钟。`setup.yaml` 中的 `decision.bar_frequency` 写的是十五分钟，指的是策略多久*采取一次行动*，不是两次观测相隔多久。若从决策频率推导隔离期和块长，结果都会是一个周期，而非十五个周期；可在输出表中，一个周期这个数看起来完全正常。
# - **时间控制参数的长度由标签期限决定。** 标签向前看十五分钟，而面板每分钟观测一次，因此每一行的结果窗口与随后十四行的结果窗口重叠。`embargo_periods` 是训练块与其后验证块之间留出的间隔。如果间隔短于标签期限，训练块末尾几行的结果就要到验证窗口内才能确定，拟合时也就看到了部分用于评分的数据。`holdout_endpoint_cutoff` 将同一原理用于留出集边界：最后一个可纳入的决策时点比边界提前一个标签期限，因为时间戳刚好落在边界内侧的 K 线，其结果要到边界外才能确定。
# - **反驳检验设计。** 在安慰剂检验中按块打乱处理变量时，`block_size` 表示多少个连续决策时点作为一块一起移动。`block_size_basis` 指明块长的依据：取标签缓冲期和处理变量自身构造窗口中较长的一个。如果块长短于重叠时段，序列依赖就会保留下来，得到的安慰剂分布会比数据所支持的更窄。这样的 p 值看似提供了反驳证据，其实并没有。
#
# 上述内容全都参与生成哈希标识。因此，只要总体、隔离期或安慰剂设计不同，相应的估计结果就会与本次结果并列登记，不会覆盖它。

# %%
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]

# 显示文字：结果变量：     `{estimand['outcome']}`，期限为 `{estimand['outcome_horizon']}`
print(f"Outcome:     {estimand['outcome']} over {estimand['outcome_horizon']}")
print(f"Treatment:   {estimand['treatment']}")
print(f"Confounders: {', '.join(estimand['confounders'])}")
# 显示文字：最后一个可纳入的决策时点：`{estimand['holdout_endpoint_cutoff']}`
print(f"Last admissible decision time: {estimand['holdout_endpoint_cutoff']}")
print(f"Identity:    {resolved.identity}")

# %% tags=["results"]
_settled = pl.DataFrame(
    {
        "setting": [
            "observation cadence",
            "label horizon",
            "embargo",
            "cross-fitting folds",
            "fold unit",
            "placebo method",
            "placebo block",
            "block basis",
            "placebo draws",
            "analysis rows",
            "decision times",
            "nuisance model",
        ],
        "value": [
            str(computation["refutation"]["observation_cadence"]),
            str(estimand["outcome_horizon"]),
            f"{computation['cv']['embargo_periods']} periods",
            str(computation["cv"]["n_folds"]),
            str(computation["cv"]["fold_unit"]),
            str(computation["refutation"]["method"]),
            f"{computation['refutation']['block_size']} periods",
            str(computation["refutation"]["block_size_basis"]),
            str(computation["refutation"]["n_placebo"]),
            f"{computation['analysis_population']['n_rows']:,}",
            f"{computation['analysis_population']['n_timestamps']:,}",
            str(computation["model"]["class"]),
        ],
    }
)
_settled

# %% [markdown]
# 按一分钟的观测间隔计算，隔离期和置换块的长度都是十六个周期。两者一致，是因为要处理同一段重叠。之所以是十六而非十五，是因为计算依据是 `labels.buffer`：本案例将其设为比十五分钟标签期限多一根 K 线，使训练行无法看到留出行用于评分的结果区间中的任何部分。`block_size_basis` 指明两个候选依据中哪一个决定了块长。这里是 `label_buffer`，因为处理变量自身的构造窗口只有一根 K 线，而标签覆盖的时段更长，安慰剂置换必须保留标签所覆盖的时段。运行时会记录所有这些设置：在这条记录的设定中，`cv.embargo_periods`、`refutation.block_size` 和 `refutation.label_buffer_steps` 都是 16。

# %% [markdown]
# <a id="3-estimating-and-registering"></a>
#
# ## 3. 估计与登记
#
# `run()` 采用交叉拟合和上述隔离期拟合两个辅助模型，根据残差估计效应，并执行安慰剂抽样。**只有在**拟合返回的效应估计值和标准误均为有限数值后，才会登记一条记录。如果缺少处理变量、缺少任何混杂变量，或分析总体为空，运行都会在写入任何内容之前失败。
#
# 登记使用解析器自身的流程，而没有调用便捷封装函数，这一选择会影响实际结果。`register_causal_run` 写入的记录不含 `identity_version`，而 `current_causal_identities` 恰好会跳过这类记录。`CausalResult.one` 从这个集合中解析结果，歧义检查也以它为依据。这样写入的记录虽然留在表中，查询时却不起作用；即使 `causal_runs` 中有一条记录，`13_model_analysis` 也不会显示任何因果证据。本笔记本是整套笔记本中最后一个沿用旧登记流程的。
#
# **再次运行本笔记本时，无须进行任何拟合。** 系统根据输入重新推导标识，注册表中已有匹配的记录，因此直接返回缓存结果。所以下文报告的所有数值都从已登记的记录中读回，不取自拟合的返回值：读者重新运行本笔记本时应看到相同的数值，而命中缓存的运行本身没有安慰剂抽样结果可供展示。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"the registered causal result for {label} is incomplete")
# 只比较决定标识的计算部分，不比较整份设定。`provenance` 记录了登记该行的运行所用的代码提交版本，因此比较整份设定就等于断言此后没有新的代码提交，而这并不是估计结果本身的性质。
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
# 以下每个数值都从已登记的记录中读回。
#
# `naive_effect` 是将混杂变量以线性项纳入回归、且不做任何正交化处理时，处理变量的系数。`dml_effect` 是用灵活模型根据混杂变量分别预测结果变量和处理变量，再从两者中各自扣除预测值后得到的相应系数。两个系数之差反映调整带来的变化，`confounding_bias_pct` 则以 DML 估计值为分母，将这一差异换算为百分比。因此，当 DML 估计值接近零时，即使两个原始效应估计值都很小，这个百分比也不稳定，差额甚至可能超过 DML 估计值本身的大小。解读时要看原始效应估计值。
#
# `dml_se_hac` 是 Newey-West 标准误，其滞后阶数由标签期限确定。如果让程序自行推断，它会退回到仅根据样本量选取滞后阶数的规则。对于结果窗口重叠的标签，这样选出的滞后阶数偏小，报告的 t 统计量会偏大。
#
# 反驳检验的 p 值是置换 p 值。如果返回有限效应估计值的安慰剂抽样次数不足规定的最少次数，就显示 `not run`。这表示测量值缺失，并非 p 值为 1。注册表将其存为 NULL，表中也如实标明，不会为未执行的检验输出一个数值。

# %% tags=["results"]
summary = pl.DataFrame(
    {
        "quantity": [
            "observations",
            "naive effect",
            "DML effect",
            "Newey-West SE",
            "t statistic",
            "p-value (Newey-West)",
            "confounding bias %",
            "refutation p (block permutation)",
            "successful placebo draws",
            "refutation class",
        ],
        "value": [
            f"{metrics['n_obs']:,}",
            f"{metrics['naive_effect']:+.3e}",
            f"{metrics['dml_effect']:+.3e}",
            f"{metrics['dml_se_hac']:.3e}",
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
# <a id="the-observed-t-statistic-against-its-placebos"></a>
#
# ### 观测 t 统计量与安慰剂 t 统计量的比较
#
# 置换检验考察的是：将处理变量按块打乱后，同一估计量有多大概率仍能从数据中得到这么大的 HAC t 统计量。按块置换保留了面板的形状，却打破了处理变量与结果变量在时间上的对应关系。检验比较 t 统计量而非效应估计值，是因为打乱后的处理变量无法再由控制变量预测，其残差几乎保留了处理变量的全部方差。这个方差是第二阶段效应估计的分母，所以每次估计安慰剂效应时，分母都比估计观测效应时更大。两种显著性指标回答的问题不同，结论可能不一致。Newey-West p 值考察在参数化误差模型下能否将效应与零区分开来；置换 p 值不需要这样的模型，但它能以多小的显著性水平拒绝原假设，取决于实际抽样次数。置换检验未能印证参数检验的结论时，应当质疑参数法标准误，因为它依赖一项关于误差的假设，而置换不需要这项假设。

# %%
# 图中绘制的是 t 统计量的分布，上面的 p 值也是用 t 统计量计算的。如果绘制原始效应，读者看到的就会是一个较窄的分布，旁边的 p 值却并非由它得出。原因是控制变量无法再预测置换后的处理变量，其残差保留了处理变量的方差，使第二阶段的分母变大。无论是否确有可检测的效应，每个安慰剂效应估计值都会被拉向零。将每次抽样的效应估计值除以其自身的标准误，就能消除这种影响。
placebo_t = np.asarray(metrics.get("placebo_t_stats") or [], dtype=float)
if placebo_t.size:
    observed_t = float(metrics["dml_effect"]) / float(metrics["dml_se_hac"])
    fig = go.Figure()
    fig.add_histogram(
        x=placebo_t, nbinsx=30, name="Placebo t-statistics", marker_color=COLORS["blue"]
    )
    fig.add_vline(
        x=observed_t,
        line_color=COLORS["amber"],
        line_width=2,
        annotation_text="observed",
    )
    # 显示文字：观测 t 统计量与分块置换所得安慰剂 t 统计量的比较
    # 显示文字：HAC t 统计量
    # 显示文字：安慰剂重复试验次数
    fig.update_layout(
        title="Observed t-statistic against its block-permutation placebos",
        xaxis_title="HAC t-statistic",
        yaxis_title="Placebo replications",
    )
    # 显示文字：分块置换所得安慰剂 HAC t 统计量的直方图，图中标出了观测到的 DML t 统计量，显示该估计结果在零分布中的位置。
    show_plotly_with_alt(
        fig,
        "Histogram of block-permutation placebo HAC t-statistics with the observed DML "
        "t-statistic marked, showing where the estimate falls in the null distribution.",
    )
    # 显示文字：安慰剂 t 统计量：抽样 `{placebo_t.size}` 次，均值为 `{placebo_t.mean():+.3f}`，标准差为 `{placebo_t.std():.3f}`。观测值为 `{observed_t:+.3f}`。
    print(
        f"Placebo t-statistics: {placebo_t.size} draws, "
        f"mean {placebo_t.mean():+.3f}, sd {placebo_t.std():.3f}. "
        f"Observed {observed_t:+.3f}."
    )
else:
    # 显示文字：这条记录未存储安慰剂 t 统计量，因此没有可供展示的零分布。在反驳检验改用 t 统计量之前登记的记录只包含安慰剂效应估计值，其中存储的 p 值不能与本图对照。
    print(
        "No placebo t-statistics are stored on this row, so there is no null distribution "
        "to show. A row registered before the refutation moved onto the t scale carries "
        "placebo effects only, and its stored p-value is not comparable with this figure."
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **根据标签期限而非单根 K 线的时长设置隔离期。** 在一分钟观测网格上，一个 15 分钟标签的结果窗口与随后十四个观测的结果窗口重叠。如果只按 K 线时长设置隔离期，而不考虑整个标签期限，大部分重叠区间就会留在训练块内，得到的效应也就部分来自模型读到了自身训练窗口中的信息。因此，解析器会从数据中测量观测间隔，而不直接采用声明的决策频率。
#
# 2. **在留出集开始前提前一个标签期限截断数据。** 当标签使用未来数据时，仅按留出集起始日期筛选还不够：最后一根获准纳入的 K 线要到越过边界后才能确定标签值。`holdout_endpoint_cutoff` 就是从边界减去一个标签期限所得的截止时点，由程序计算，无须手动填写。
#
# 3. **显式声明缩减参数，不手动截取数据。** 本笔记本过去自行施加的上限现已成为预览运行的缩减参数，正式运行会拒绝这一参数。执行级别也须明确声明，不再根据是否碰巧设置了上限来推断。这样，有上限的估计就不会与全量估计混淆，因为两者分属不同的执行级别，以不同标识写入不同位置。
#
# 4. **两种显著性指标不能互换。** 参数法标准误对误差模型作出假设；置换检验不需要这个假设，但它能以多小的显著性水平拒绝原假设，取决于实际重复次数。应同时报告两者；若结论不一致，应据此质疑参数法的结果，不能用取平均的方式抹去分歧。
#
# **已知局限。** 仅凭这些数据无法检验上述三个识别假设。反驳检验只为评估估计量提供间接证据，无法验证这些假设。效应以 `signed_vol_share` 每变动一个单位来衡量；要将其换算为有交易意义的量，还需要知道该变量的离散程度，这一信息由 [`17_costs`](17_costs.ipynb) 提供。此外，估计结果只适用于本案例纳入的留出集之前的面板数据，不能推广到一般意义上的 NASDAQ-100 订单流。
