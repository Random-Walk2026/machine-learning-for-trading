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
# <a id="causal-dml-for-us-firm-characteristics"></a>
#
# # 美国公司特征的因果双重机器学习
#
# 本笔记本考察控制四项已观测风险特征后，过去第 12 个月至第 2 个月的动量是否能预测下月收益。采用扩展窗口的双重机器学习（DML），同一决策月的所有公司都放在每折边界的同一侧，最终的 2016 年留出期完全不参与分析。估计值和两种不确定性检验均从本次运行登记的记录读取。
#
# **学习目标**
#
# - 用较早决策月份拟合的辅助模型，分别提取动量和收益的残差。
# - 在完全相同的折外样本上，将调整后效应与朴素 OLS 比较。
# - 采用面板稳健推断和保留实体结构的区组置换反驳检验。
# - 区分条件因果估计与证明所有混杂因素均已观测的主张。
#
# **书中对应内容：** 第 15 章，跨数据集的因果证据。
#
# **前置条件：** `03_financial_features` 和 `04_evaluation`。

# %%
# 中文说明
# 针对面板结构的因果 DML，最终留出期不参与分析。
"""Panel-aware causal DML that leaves the final holdout out of the analysis."""

import warnings

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import causal_supersedes, open_study, primary_label
from utils.modeling import load_configs
from utils.style import COLORS, add_message_title

# 仓库中的 `matplotlibrc` 为每张图启用约束布局，`add_message_title` 又通过 `tight_layout` 预留标题间距，两者同时使用会在每幅图上触发警告。警告来自内核的临时模块，导致提交的单元格输出含有 `/tmp/ipykernel_<pid>/` 路径，清理器无法改写该路径，便拒绝为笔记本签记。这里只按消息内容筛除相关警告，不用笼统的 `filterwarnings("ignore")`，与分析有关的警告仍会显示。
warnings.filterwarnings("ignore", message="The figure layout has changed to tight")

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
LABEL = ""
CONFIG_NAME = ""
# 本次运行取代的因果记录标识，填写纯哈希。标识的源代码组成部分是 `case_studies/utils/causal.py` 中声明的整数 `CAUSAL_RUNNER_VERSION`，并不计算整个文件的哈希。因此编辑估计器后必须手工提高该常数，标识才会改变；若变更影响登记值却未更新版本，后续运行会命中缓存，在新代码下提供旧数值。提高常数后，同一拟合会有新标识；一个标签若有两个当前标识，`CausalResult.one` 就无法解析。登记时即拒绝这种写入，以免数小时后下游笔记本才遇到歧义，所以重拟合需在此声明取代哪个标识。留空表示拟合本身必须只留下一个当前标识。Papermill 以字符串传参，所以这里用 str。此次变更让区组置换反驳检验改为比较 HAC t 统计量，取代原始效应，因此 CAUSAL_RUNNER_VERSION 及全部因果标识都发生变化。下列行的 p 值是依据被压缩的安慰剂效应计算的；此次以新行取代旧行，是因为统计量改变。标识来自各登记库截至 2026-09-10 各标签当前正式生效的记录。
SUPERSEDES_CAUSAL: str = "96b84e61bab8"

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-the-request"></a>
#
# ## 1. 请求
#
# 因果请求指明方法、提供收益结果的标签，以及包含 DML 计算预算的配置。分析所需的其余事项均由本案例自身的声明在下面解析确定。
#
# 标签与策略章节所交易的标签相同，配置取本案例为此标签声明的第一种。**此配置的 `max_samples` 在这里不适用。** 正式请求解析声明的全部总体；行数上限只能通过 `preview_reductions` 传给解析器，而正式请求不允许携带它，故解析出的规格相应记录 `max_samples: 0`。预设仍声明上限，因为尚有六个案例的 DML 阶段没有迁移至这条路径，仍读取它作为默认值。上限影响样本规模：限行时只纳入最近且可完整容纳的决策月份，即面板最后两年，而不是整个面板。

# %%
label = LABEL or primary_label(study)
config_name = CONFIG_NAME or str(load_configs(CASE_STUDY_ID, label, "causal_dml")[0]["config_name"])
request = study.causal(
    method="dml",
    label=label,
    config_name=config_name,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    # 只有登记库已为该标签保存当前标识时，声明的哈希才有意义。读者克隆的仓库没有因果记录，若指名一个不存在的前序记录，要等模型拟合及所有安慰剂重拟合完成后才会在登记时报错。解析由共享代码完成，各笔记本无需按层级分支。
    supersedes=causal_supersedes(
        study,
        SUPERSEDES_CAUSAL,
        label,
        labels=[label],
        execution_tier=EXECUTION_TIER,
    ),
)
resolved = request.resolve()
# 显示文字：`{request.method}` | 标签 `{label}` | 配置 `{config_name}`
print(f"{request.method} | label {label} | configuration {config_name}")
# 显示文字：因果运行标识：`{resolved.identity}`
print(f"Causal identity: {resolved.identity}")

# %% [markdown]
# <a id="2-what-the-resolver-decided"></a>
#
# ## 2. 解析器确定了什么
#
# 解析器读取面板、将留出期封存，并在拟合前确定估计依赖的所有量。其中 `n_rows` 与 `n_timestamps` 描述封存后用于分析的样本。边界按公司设定：某公司的观测数不超过缓冲期长度，就不贡献样本，不会因此把所有公司的边界一起往前推。
#
# `holdout_endpoint_cutoff` 是各公司截止点中最晚的一个。逐家公司封存时，记录这个总体标量最为准确：没有公司保留落在自身截止点或更晚的行，而且没有任何公司的截止点晚于该值。

# %%
spec = resolved.spec
estimand = spec["computation"]["estimand"]
population = spec["computation"]["analysis_population"]
cv = spec["computation"]["cv"]
design = pl.DataFrame(
    {
        "outcome": [estimand["outcome"]],
        "treatment": [estimand["treatment"]],
        "confounders": [", ".join(estimand["confounders"])],
        "n_rows": [population["n_rows"]],
        "n_timestamps": [population["n_timestamps"]],
        "folds": [cv["n_folds"]],
        "embargo_periods": [cv["embargo_periods"]],
        "holdout_endpoint_cutoff": [estimand["holdout_endpoint_cutoff"][:10]],
    }
)
design

# %% [markdown]
# <a id="the-embargo-the-permutation-block-and-the-outcome-horizon-answer-different-questions"></a>
#
# ### 隔离期、置换区组与结果跨度回答不同的问题
#
# **隔离期**将一折中的训练月份与测试月份隔开，以免训练结束时尚未完全实现的标签又被用于测试评分。**置换区组**的长度取决于安慰剂检验需要保留的序列依赖尺度。若用短于该尺度的区组打乱顺序，就会拆散相依的观测，使安慰剂抽样趋近于独立抽样。这样的置换检验太容易通过，因而无法说明问题。**结果跨度**表示标签在自身时间戳之后还要多久才完全实现。它决定 Newey–West 带宽的下限，因为相邻结果会在这一跨度内重叠。
#
# 这里分别确定这三个量，下表以面板自身的观测步数为单位逐项列出。`labels.buffer` 为 `1M`，在月度面板中相当于一个观测。`labels.horizons` 为这个标签声明的是 `0D`。发布的数据将一个月月末观测到的特征与下个月取得的收益配对，并用取得收益的月份标记该行。因此，到该行所标的时间，收益已经实现，相邻标签的收益期没有重叠。`label_horizon_steps` 显示为 1 而非 0，是因为步数下限为一个观测：即使跨度短于一根价格柱，也覆盖了结果实现时所在的那根柱。解读时，该列表示步数下限，`0D` 的声明才说明收益期是否重叠。没有重叠时，带宽由样本量规则决定。
#
# 置换区组的依据与上述两项不同。处理变量是从十二个月前到两个月前的累计收益，因此无论标签如何定义，处理变量在整个构造窗口内都具有自相关。`block_size_basis` 记录了确定区组长度时采用的是两个候选量中的哪一个。`config/setup.yaml` 中的 `causal.treatment_window` 明确声明这个窗口，因为靠猜测判断某列由窗口列表中的哪一项构造，可能得到一个看似合理的错误数值。
#
# **若按标签缓冲期确定区组长度，就会把区组设得过短。** 这里的缓冲期为一个月。把十二个月动量按一个月的区组置换，近似于沿时间轴独立打乱动量值。此时 p 值不再支持其表面含义，据此登记的反驳检验证据也比看起来弱。手工组装登记调用有类似的问题：若封装程序未写入 `current_causal_identities` 所要求的 `identity_version`，留下的记录就无法被任何调用方解析。在这里解析请求可以同时避免这两个问题，共享代码统一为所有运行 DML 的案例确定区组与标识。
#
# 实际观测频率也会被记录。这样，某家公司的历史数据一旦出现断档，区组就会在断档处结束，置换不会跨过断档。

# %%
refutation_design = pl.DataFrame(
    {k: [v] for k, v in spec["computation"]["refutation"].items() if not isinstance(v, dict)}
)
refutation_design.select(
    "block_size",
    "block_size_basis",
    "label_buffer_steps",
    "label_horizon_steps",
    "treatment_window_steps",
    "n_placebo",
    "observation_cadence",
)

# %% [markdown]
# <a id="3-fit-refute-and-register"></a>
#
# ## 3. 拟合、反驳检验与登记
#
# 各折在较早月份训练，经过隔离期后在较晚月份评分。Driscoll–Kraay 推断按月汇总第二阶段得分，允许同一决策时点的不同公司存在一般性的相依。朴素比较严格使用有折外 DML 残差的那些行。安慰剂对每家公司的处理历史按连续区组置换，然后重新拟合，这是调用中最耗时的部分。
#
# 因果 DML 估计处理效应，所以有独立的登记表。会改变估计结果的因素都纳入上面打印的标识：折与隔离期的安排、安慰剂设计和种子、结果跨度、案例声明的配置，以及封存后的样本。任何一项有别就形成不同标识。若登记库已有该标识，重跑笔记本只读取现有记录。

# %%
result = resolved.run()
metrics = result.metrics
if not result.complete:
    # 安慰剂重拟合大多失败时，登记的 p 值为空，下面的数值格式化也会出错。关键是必须停止：这一行已经在登记库中，若再执行只会读取缓存，缺失的反驳检验不会重算。
    raise ValueError(
        f"causal identity {result.hash} registered an incomplete result - "
        f"n_obs={metrics.get('n_obs')}, effect={metrics.get('dml_effect')}, "
        f"refutation_p={metrics.get('refutation_p')}. Delete the row and re-run rather "
        "than reading it."
    )
# 抽样次数与结果是否完整是两个问题。抽样次数字段是在一次迁移中新增的，因此凡是在该列出现之前写入的记录，无论当时的运行情况如何，该字段一律为 None。若完整性检查要求该字段有值，就会把这些旧记录全部判为不完整。因此，对这类记录，由抽样次数推导的两项结果——p 值下限和检验结论——在此均报告为不可用，不从空值计算。
draws = metrics.get("refutation_n_successful")
placebo_p_floor = 1.0 / (draws + 1) if draws is not None else None
# 有些 p 值为空的行仍标记为 COMPLETE，因此上面的停止条件捕捉不到它：按约定，若配置不要求任何安慰剂，无 p 值也属于完整（research/causal.py，`requested == 0`）。若将其直接格式化，会在登记已完成、坐标轴已绘出的情况下，在生成图副标题时发生异常。这里像上一行处理抽样次数一样，明确处理空值。
refutation_p = metrics["refutation_p"]
refutation_clause = (
    "no permutation test was run"
    if refutation_p is None
    else f"permutation p {refutation_p:.3f} over "
    + (f"{draws} successful refits" if draws is not None else "an unrecorded draw count")
)
# 显示文字：已登记的因果运行标识：`{result.hash}`（`{result.execution_tier}`）
print(f"Registered causal identity: {result.hash} ({result.execution_tier})")

# %% [markdown]
# <a id="4-adjusted-and-naive-estimates-use-the-same-sample"></a>
#
# ## 4. 调整后估计与朴素估计使用相同样本
#
# 两者的差异反映估计对已观测混杂因素集合的敏感性，不能证明条件可忽略性、重叠性或无干扰假设成立。

# %%
effect_table = pl.DataFrame(
    {
        "estimate": ["Naive OLS", "DML adjusted"],
        "monthly_effect": [metrics["naive_effect"], metrics["dml_effect"]],
        "basis_points": [metrics["naive_effect"] * 10_000, metrics["dml_effect"] * 10_000],
        "observations": [metrics["n_obs"], metrics["n_obs"]],
    }
)
effect_table

# %% [markdown]
# <a id="5-read-the-estimate-against-its-own-uncertainty"></a>
#
# ## 5. 结合估计自身的不确定性解读
#
# 下面的带状区间为 DML 系数加减 1.96 倍 Driscoll–Kraay 标准误，采用正态近似，**并非**登记的 `p_hac` 所隐含的区间。该 p 值按第二阶段时期数使用 Student t 分布，登记库没有保存时期数，所以读者不能从记录精确反推出区间。在这里的时期数下两者数值接近，但含义仍有区别。带状区间使用有记录的数值绘制。朴素估计取相同行，因此在同一轴上以点表示；两者的距离体现调整影响。单位都是每月基点数。
#
# 图中每个数都从登记行读回，因此现场拟合与读取缓存时重绘完全相同。安慰剂抽样本身未保存，行中只存经验 p 值和成功重拟合的次数，所以用这两个数值报告检验，而不画日后无法复现的直方图。

# %%
effect_bps = metrics["dml_effect"] * 10_000
half_width = 1.96 * metrics["dml_se_hac"] * 10_000
lo, hi = effect_bps - half_width, effect_bps + half_width
separable = lo > 0 or hi < 0

fig, ax = plt.subplots(figsize=(9, 3))
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)
ax.hlines(0, lo, hi, color=COLORS["blue"], linewidth=3)
# 显示文字：DML 调整后估计
ax.scatter([effect_bps], [0], color=COLORS["blue"], zorder=3, label="DML adjusted")
# 显示文字：朴素 OLS
ax.scatter(
    [metrics["naive_effect"] * 10_000],
    [0],
    color=COLORS["copper"],
    marker="D",
    zorder=3,
    label="Naive OLS",
)
# 显示文字：月度处理效应（基点）
ax.set(xlabel="Monthly treatment effect (basis points)", yticks=[])
ax.legend(frameon=False, loc="upper left")
# 显示文字：调整改变了估计值，按其自身的标准误可与零区分
# 显示文字：调整改变了估计值，但按其自身的标准误仍无法与零区分
# 显示文字：效应 +/-1.96 倍 Driscoll–Kraay 标准误，[`{lo:+.1f}`，`{hi:+.1f}`] 个基点；
add_message_title(
    ax,
    (
        "Adjusting moves the estimate, and its own standard error separates it from zero"
        if separable
        else "Adjusting moves the estimate, but its own standard error does not separate it from zero"
    ),
    subtitle=(
        f"effect +/-1.96 Driscoll-Kraay standard errors, [{lo:+.1f}, {hi:+.1f}] bps; "
        + refutation_clause
    ),
)
fig.tight_layout(rect=(0, 0, 1, 0.82))
fig.show()

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 本次运行得到了什么
#
# 在一个单元格中汇集本笔记本报告的所有数值，让它们在重跑时一同更新。`placebo_p_floor` 是成功安慰剂抽样次数加一的倒数，即此规模置换检验能报告的最小 p 值。`refutation_class` 同时依据 p 值与抽样次数推导；若抽样太少，在任何情况下都不可能拒绝原假设，就不应报告为“未能拒绝”。

# %% tags=["results"]
pl.DataFrame(
    {
        "causal_hash": [result.hash],
        "observations": [metrics["n_obs"]],
        "dml_bps_per_month": [metrics["dml_effect"] * 10_000],
        "naive_bps_per_month": [metrics["naive_effect"] * 10_000],
        "se_hac_bps": [metrics["dml_se_hac"] * 10_000],
        "p_hac": [metrics["p_value_hac"]],
        "confounding_bias_pct": [metrics["confounding_bias_pct"]],
        "placebo_p": [metrics["refutation_p"]],
        "placebo_p_floor": [placebo_p_floor],
        "placebo_block_months": [spec["computation"]["refutation"]["block_size"]],
        "refutation_class": [metrics["refutation_class"]],
    }
)

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# - 这是开发阶段对动量信号的稳健性诊断。预测与策略选择位于下游，使用的是不同证据。
# - 解读系数时要结合 Driscoll–Kraay 标准误。该标准误允许时间相依，也允许同一决策月的公司之间相关，对这样宽的面板，IID 标准误无法做到这一点。
# - 朴素 OLS 与调整后估计基于相同的折外行，差值衡量对已观测混杂因素的敏感性，不受两个估计器样本观测数不同的影响。
# - 无论估计多极端，置换 p 值都不可能低于其下限；落在下限意味着只能给出界限。区组置换扰动处理发生的时间，并不消除混杂。
# - 区组覆盖处理特征自身的构造窗口，因此安慰剂保留了从十二个月前至两个月前的动量固有的相依结构，p 值得以反映时点关系。变化的是数字的含义，数字本身不一定改变：合理的置换与不合理的置换可能给出同一个 p 值，要判断是哪一种，须看区组设计。
# - 应结合系数自身的不确定性解读反驳检验。如果按 Driscoll–Kraay 标准误都无法将估计与零区分，那么无论针对该估计的安慰剂检验得出什么结果，都很难说明太多。
# - 控制 Beta、IdioVol、LME 和 Variance 不能证明条件可忽略性、重叠性或无干扰假设成立。上述每一步均在 2016 年留出期之前结束。
