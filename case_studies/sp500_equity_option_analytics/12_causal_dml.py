# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     notebook_metadata_filter: -papermill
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
# <a id="sp-500-equityoption---iv-rv-spread-causal-dml-sensitivity-analysis"></a>
#
# # 标普 500 股票与期权——隐含与已实现波动率之差：因果 DML 敏感性分析
#
# 控制可观测混杂因素后，隐含波动率与已实现波动率之差同未来股票收益之间的负相关还存在吗？本笔记本使用当前成份股名单回溯构成面板，结合日频期权衍生特征，对 `ivrv_spread` 应用双重机器学习（DML）。
#
# **选取处理变量的理由**：IV-RV 差值反映期权可能的错误定价：当隐含波动率高于已实现波动率时，期权显得“昂贵”。20 日已实现波动率、21 日股票动量以及 25 Delta、30 天期风险逆转偏斜均可能混杂这种关系，因为三者都会随投资者的恐惧和持仓调整而变化。
#
# 待估计量、分析总体、交叉拟合的时间划分以及反证检验设计都由共用因果分析请求解析。该请求验证处理变量和每项混杂因素均存在，排除结果窗口触及留出期的行，保留每个决策时点的完整横截面，在交叉拟合时设置隔离期，并将安慰剂置换的分块设计写入因果运行身份。本笔记本检查解析内容、执行并报告结果。
#
# **学习目标**：
#
# - 在探索性因果分析中严格隔离留出期。
# - 从解析后的规格读出待估计量和时间控制设置。
# - 将调整后的估计与朴素 OLS 及分块置换零分布比较。
#
# **对应书中章节**：第 15 章，第 15.7 节（案例研究中的因果证据）。
#
# **先修要求**：`03_financial_features.py`、`04_model_based_features.py`

# %% [markdown]
# <a id="identifying-assumptions"></a>
#
# ## 识别假设
#
# DML 只有在以下三个假设成立时才能识别因果效应：
#
# 1. **条件可忽略性**：不存在未观测混杂因素，即处理与结果之间的所有后门路径都被已观测混杂因素阻断。
# 2. **重叠性（正值性）**：给定混杂因素，每个单位都具有接受各个处理水平的非零可能性。
# 3. **稳定单位处理值假设（SUTVA）**：某个单位接受的处理不影响其他单位的结果。
#
# 这些假设不能直接检验。下面的反证检验只能提供间接证据，不能证明假设成立。

# %%
# 中文说明
# 估计并登记已配置的股票与期权因果 DML 规格。
"""Estimate and register the configured equity-option causal DML specification."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from case_studies.research import ExecutionTier, causal_supersedes, open_study
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
PRIMARY_LABEL = ""
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
FORCE_RETRAIN = False
# 执行层级必须显式声明，不能根据某项缩减参数碰巧被设置来推断。如果缩减运行仍直接打开案例自身的产物，就会向正式路径写入。另一项必要条件是 WORKSPACE，预览没有它就无独立位置可写。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
# 此处要点名的哈希并非 `b47bd0ec208a`。那是 2026-08-26 的受限拟合，只有 37,240 行，占本次请求解析面板的 9.9%；当时的规格中没有 `identity_version`，故 `current_causal_identities` 不返回它，也没有读者会解析到它。它属于失去引用的孤立记录，并非被现行规则取代的当前前任；若点名它，写入会因声明了非现任前代而失败。`18f777683c40` 是其后生成且目前生效的全量面板记录，本次运行停用的是后者。
#
# 这个值必须对照登记库解析。`run-production-notebook.sh` 执行时没有传入任何参数覆盖值，因此，如果哈希只通过参数覆盖提供，就无法写入正式记录。在读者的克隆中，登记库没有任何因果记录，`causal_supersedes` 会省略替代声明，因此提交到代码库中的同一个值适用于两种环境。如果值填错，等到拟合和全部 100 次安慰剂重拟合都已完成，登记库才会拒绝写入。
# 本次运行停用下述旧记录。分块置换反证检验现已改为比较 HAC t 统计量，此前比较的是原始效应值。为此，CAUSAL_RUNNER_VERSION 已更新，所有因果身份也随之改变。下述旧记录的 p 值是用向零收缩的安慰剂效应计算出来的。本次运行取代这些记录，是因为比较所用的统计量变了，旧记录的算术计算本身没有错。这些身份于 2026-09-10 从各登记库中读取，分别对应每个标签当时生效的标准因果身份。
SUPERSEDES_CAUSAL: str = "18f777683c40"

# %% [markdown]
# <a id="resolve-the-estimand-and-analysis-population"></a>
#
# ## 解析待估计量与分析总体
#
# 若折数、样本数、证券数或安慰剂次数设了非零上限，就明确声明为预览。这些限制会进入运行身份，结果不纳入标准证据，避免以缩减估计冒充正式发布值。

# %%
setup = yaml.safe_load((get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

if FORCE_RETRAIN:
    raise ValueError("an identical complete causal request is reused; change the request to refit")

REDUCTION_PARAMETERS = {
    "max_symbols": MAX_SYMBOLS or None,
    "n_folds": CV_FOLDS or None,
    "max_samples": MAX_SAMPLES or None,
    "n_placebo": N_PLACEBO or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
tier = ExecutionTier(EXECUTION_TIER)
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare at least one reduction")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")

study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)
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
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]
# 种子取自运行身份。估计依赖的是 `dml.yaml` 所声明的种子；它进入解析后的规格，也进入哈希。若再添加一个笔记本参数，读者即使调整也不会真正改变拟合，更糟的是身份不会改变，系统可能按一个实际从未用过的种子重载缓存结果。干扰参数估计器及安慰剂置换均明确传入该种子；进程级全局设置覆盖栈中读取全局种子的其他部分。
set_global_seeds(int(resolved.spec["seed"]))

# 显示文字：案例研究：`{CASE_STUDY_ID}`
print(f"Case study: {CASE_STUDY_ID}")
print(f"Treatment: {estimand['treatment']}")
# 显示文字：结果变量：`{estimand['outcome']}`（期限 `{estimand['outcome_horizon']}`）
print(f"Outcome: {estimand['outcome']} (horizon {estimand['outcome_horizon']})")
print(f"Confounders: {', '.join(estimand['confounders'])}")
# 显示文字：执行层级：`{tier.value}`｜种子 `{resolved.spec['seed']}`
print(f"Execution tier: {tier.value} | seed {resolved.spec['seed']}")
# 显示文字：允许纳入的最晚结果终点：`{estimand['holdout_endpoint_cutoff']}`
print(f"Last admissible outcome endpoint: {estimand['holdout_endpoint_cutoff']}")

# %% [markdown]
# > **适用范围**：这是开发期敏感性分析。请求会排除任何结果窗口可能超过 `holdout_endpoint_cutoff` 的观测，并保留完整横截面，使分折和隔离期边界都不切开同一决策时点。留出期没有用于评估。
#
# > **研究总体**：源股票池使用当前成份股名单，没有恢复历史各时点的标普 500 成份股。在名单确定日以前已被剔除的公司均不在其中。因此估计描述的是开发期对这份名单的回溯，不能推广至指数历史成份调整过程或未来的标普 500 总体。

# %% [markdown]
# <a id="1-inspect-the-temporal-controls"></a>
#
# ## 1. 检查时间控制设置
#
# 以下三个量共同决定如何测量效应，并分别回答不同问题。
#
# **隔离期**把同一折的训练窗口与测试窗口分开，避免训练标签所覆盖的结果到测试开始时仍未结束。它由 `labels.buffer` 指定，而且有意设得比所保护的结果期限更长，因此不能由隔离长度推断结果长度。**结果期限**表示单个结果保持未决多长时间，用来确定 Driscoll–Kraay 带宽；若带宽比连续结果的重叠期短，会低估标准误。**置换块大小**要覆盖安慰剂检验应保留的依赖尺度；块若太短，就会拆散相关观测，使安慰剂近似独立抽样。这样的置换很容易通过，提供不了有意义的证据。
#
# **有两个尺度都应由置换块覆盖。** 一个是结果期限，另一个是处理变量本身的持续性。`ivrv_spread` 从隐含波动率中减去 20 个交易日滚动已实现波动率，相邻值共用大部分输入，即便标签本身没有重叠，差值也会在该滚动窗口内保持相关。本例中这一尺度较长，由 `config/setup.yaml` 的 `causal.treatment_window` 与生成它的推导一同声明，因为不能从列名自动读出构造窗口。
#
# 表中将本次实际使用的块大小与应覆盖的两个尺度并列。这些值取自解析后的规格，而非 `setup.yaml` 本身，因此能够显示运行实际用了什么。

# %%
pl.DataFrame(
    {
        "label": [resolved.spec["label"]],
        "cross_fitting_folds": [computation["cv"]["n_folds"]],
        "embargo_periods": [computation["cv"]["embargo_periods"]],
        "fold_unit": [computation["cv"]["fold_unit"]],
        "label_buffer_steps": [computation["refutation"]["label_buffer_steps"]],
        "label_horizon_steps": [computation["refutation"]["label_horizon_steps"]],
        "treatment_window_steps": [computation["refutation"]["treatment_window_steps"]],
        "placebo_method": [computation["refutation"]["method"]],
        "placebo_block_size": [computation["refutation"]["block_size"]],
        "block_size_basis": [computation["refutation"]["block_size_basis"]],
        "placebo_draws": [computation["refutation"]["n_placebo"]],
        "analysis_rows": [computation["analysis_population"]["n_rows"]],
        "analysis_timestamps": [computation["analysis_population"]["n_timestamps"]],
        "analysis_key_digest": [computation["analysis_population"]["key_digest"]],
    }
)

# %% [markdown]
# <a id="2-estimate-or-reload-the-causal-result"></a>
#
# ## 2. 估计或重新载入因果结果
#
# 只有拟合返回有限的效应估计及 HAC 标准误，才会写入登记库。缺少处理变量、混杂因素或有效分析总体，都应在写入任何因果记录之前失败。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"the causal result for {label} is incomplete")
# 比较决定身份的计算字段。`provenance` 记录登记该结果时的 git 提交；若要求整个规格相同，则代码库只要有过任何提交，之后重跑就会失败，相当于断言此后无人提交过修改，这并非因果估计的必要性质。
if result.spec["computation"] != computation:
    raise RuntimeError(f"the registered causal computation for {label} differs")
reloaded = request.resolve().run()
if reloaded.hash != result.hash:
    raise RuntimeError(f"reloading the causal request for {label} changed its identity")

# 显示文字：已登记的因果身份：`{result.hash}`
print(f"Registered causal identity: {result.hash}")

# %% [markdown]
# <a id="3-statistical-assessment"></a>
#
# ## 3. 统计评估
#
# 混杂偏差定义为：
#
# $$\text{Bias \%} = \frac{\hat{\theta}_{\text{naive}} - \hat{\theta}_{\text{DML}}}{|\hat{\theta}_{\text{DML}}|} \times 100$$
#
# 正值表示朴素估计的系数比调整后的系数更偏正；解读符号时应把两个系数放在一起看。
#
# 两项诊断回答不同问题。Driscoll–Kraay 推断检验的是，允许面板存在依赖关系后，调整系数能否区别于零。分块置换检验打乱处理与结果的时序关系，同时保留各实体处理值的短期依赖，观察估计量的大小是否异常。两者均不能验证不存在未观测混杂的假设。
#
# 下方两个计数对应不同总体。**分析总体**是请求按待估计量和留出边界解析出的全部合格行。**交叉拟合观测**则是其中具有折外残差的子集，也是系数真正使用的样本。若某行不在任何一折的验证窗口，就不会对系数作出贡献。
#
# 反证结论同时取决于 p 值**以及**成功完成的安慰剂重拟合次数，因为单看 p 值无法判断有效抽样次数是否足以拒绝原假设。
#
# **请结合运行在反证结果之前打印的警示解读。** 它报告置换无法移动的处理行比例。某证券的连续区段若装不下两个块，相关行就被冻结；采用 20 个交易日的块至少需要 40 个连续可用交易日才能置换。日频期权面板中每段报价中断都会开启新区段，因此会冻结相当比例的行。冻结行在每次安慰剂中都保留原始处理值，导致安慰剂分布向观测估计靠近，p 值被推向 **1**。该偏差不利于拒绝原假设，因此在冻结比例很高时仍通过的反证，其实比数字看起来经受了更严格的检验。这与通常对冻结比例的直觉相反，不能未经核对就作结论。

# %%
metrics = result.metrics
dml_effect = metrics["dml_effect"]
se_hac = metrics["dml_se_hac"]
refutation_p = metrics["refutation_p"]

# 显示文字：分析总体：`{computation['analysis_population']['n_rows']:,}` 行
print(f"Analysis population: {computation['analysis_population']['n_rows']:,} rows")
# 显示文字：交叉拟合观测数：`{metrics['n_obs']:,}`
print(f"Cross-fitted observations: {metrics['n_obs']:,}")
# 显示文字：朴素 OLS 效应：`{metrics['naive_effect']:+.6f}`
print(f"Naive OLS effect:  {metrics['naive_effect']:+.6f}")
# 显示文字：调整后效应（DML）：`{dml_effect:+.6f}`（HAC 标准误 `{se_hac:.6f}`）
print(f"Adjusted (DML):    {dml_effect:+.6f}  (HAC SE {se_hac:.6f})")
print(f"95% interval:      [{dml_effect - 1.96 * se_hac:+.6f}, {dml_effect + 1.96 * se_hac:+.6f}]")
# 显示文字：混杂偏差：`{metrics['confounding_bias_pct']:+.2f}`%
print(f"Confounding bias:  {metrics['confounding_bias_pct']:+.2f}%")
# 显示文字：p 值（HAC）：`{metrics['p_value_hac']:.4f}`
print(f"p-value (HAC):     {metrics['p_value_hac']:.4f}")
# 显示文字：在 5% 水平是否显著：`{('Yes' if metrics['p_value_hac'] < 0.05 else 'No')}`
print(f"  Significant at 5%: {'Yes' if metrics['p_value_hac'] < 0.05 else 'No'}")
# 显示文字：反证结果：`{metrics['refutation_class']}`（p=`{refutation_p:.4f}`，成功抽样 `{metrics['refutation_n_successful']}` 次）
print(
    f"Refutation:        {metrics['refutation_class']} "
    f"(p={refutation_p:.4f}, {metrics['refutation_n_successful']} successful draws)"
)

# %% [markdown]
# **解释**：DML 系数是调整后的条件估计，无法证明人为改变 IV-RV 差就会改变收益。它的因果解释仍取决于上方列出的识别假设。比较朴素系数和调整后的系数，可以看出可观测混杂因素怎样影响对两者关联的估计。
#
# 将本结果与标普 500 期权案例对照，可以理解为何必须逐个处理－结果对评估混杂，而不能仅根据它们属于同一个市场就推断。
#
# > **何时需要质疑特别大的 DML 校正？** 若从朴素估计到 DML 的效应放大超过 5 倍，值得仔细检查。可能原因有：(1) 干扰参数模型过拟合，剔除了与结果相关的变异；(2) 类似弱工具变量的情形，处理残差的方差很低；(3) 真实混杂极强，朴素 OLS 完全漏掉了。反证检验有助于区分 (3) 与 (1–2)：若安慰剂效应也被大幅放大，DML 校正可能不可靠。

# %% [markdown]
# <a id="permutation-distribution"></a>
#
# ### 置换分布
#
# 把经调整的估计与实体内部按块置换处理变量所得的安慰剂分布相比，使用 t 统计量尺度。置换会切断处理变量与混杂因素的关系，因此留给第二阶段的处理残差保有较大的方差；每个安慰剂效应的分母都比观测效应的大。在原始效应尺度上，无论有无真实信号，这都会让安慰剂分布向零收缩。将每次抽样除以其自身标准误，就能消掉这种机械收缩。

# %%
placebo_t_arr = np.asarray(metrics.get("placebo_t_stats") or [], dtype=float)
if placebo_t_arr.size == 0:
    # 登记库将模拟抽样值与 p 值并存。因此，若此处是空数组，说明这条记录写于该列出现之前，不代表当时没有执行反证。应说明区别，而不应画出空坐标轴。
    # 显示文字：这条因果记录早于安慰剂 t 统计量的存档；p 值按这一统计量的尺度计算，请以上方 p 值解读检验。
    print(
        "This causal row predates the stored placebo t-statistics, which are the scale the "
        "p-value is computed on; the p-value above is the test."
    )
else:
    observed_t = dml_effect / se_hac
    fig, ax = plt.subplots(figsize=FIGSIZE["single"])
    # 显示文字：安慰剂 t 统计量
    ax.hist(
        placebo_t_arr,
        bins=30,
        color=COLORS["silver_muted"],
        edgecolor=COLORS["neutral"],
        linewidth=0.5,
        label="Placebo t-statistics",
    )
    # 显示文字：实测 t 统计量（`{observed_t:+.2f}`）
    ax.axvline(
        observed_t,
        color=COLORS["negative"] if observed_t < 0 else COLORS["positive"],
        linewidth=2,
        label=f"Observed t-statistic ({observed_t:+.2f})",
    )
    relation = "outside" if refutation_p < 0.05 else "inside"
    # 显示文字：调整后的估计相对于安慰剂中央区间的位置：`{relation}`
    # 显示文字：实体内部置换，每块 `{computation['refutation']['block_size']}` 个交易日
    add_message_title(
        ax,
        f"The adjusted estimate falls {relation} the central placebo range",
        subtitle=(
            f"Within-entity permutation in blocks of "
            f"{computation['refutation']['block_size']} sessions"
        ),
    )
    # 显示文字：Driscoll–Kraay t 统计量
    ax.set_xlabel("Driscoll-Kraay t-statistic")
    ax.set_ylabel("Count")
    ax.legend()
    plt.show()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **从不读取留出期**：请求排除所有结果窗口可能越过留出终点界限的观测，避免探索性因果诊断影响或耗用最终评估窗口。
#
# 2. **结合考虑面板依赖的标准误解读系数**：DML 估计表示 IV-RV 差每增加一个年化单位，对应的五日收益变化。所附 Driscoll–Kraay 标准误同时允许序列依赖和横截面依赖，不能仅凭系数是否偏离零判断。
#
# 3. **在完全相同的行上比较朴素 OLS 与 DML**：`confounding_bias_pct` 将二者差值表示为调整后估计绝对值的比例。两者均在交叉拟合观测上计算，即上文两个计数中较小者，而非整个分析总体，因此差异反映调整作用，而非换了样本。
#
# 4. **待估计量参与确定运行身份**：处理、混杂因素、时间划分和反证设计都写入参与哈希的规格。改变块长、安慰剂次数、种子、折数或总体，会登记为独立结果，不覆盖前次运行。
#
# 5. **反证涉及时间关系，并不能排除混杂**：要作因果解释，仍需条件可忽略性、重叠性及 SUTVA。此处没有一项检验能证明这些假设成立。
