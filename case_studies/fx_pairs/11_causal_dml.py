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
# <a id="causal-dml---fx-momentum"></a>
#
# # 因果双重机器学习：外汇动量
#
# 双重机器学习先灵活调整配置中指定的波动率与价格状态变量，再估计指定动量处理对应的效应。这里考察的是因果目标量，并非预测模型配置，所以结果单独保存，不进入预测目录和回测选择。
#
# 共用请求会核对处理变量及每个混杂变量是否存在，剔除收益期限伸入留出期的结果；限制样本量时仍保留同一时间戳的完整横截面；在交叉拟合辅助模型时设置时间隔离期，并将分块安慰剂设计记入因果标识。
#
# **学习目标**
#
# - 估计之前检查处理变量、混杂因素、时间安排与证伪方案。
# - 执行与直接通过 Python 调用时相同的因果请求。
# - 将因果证据与预测模型族的比较和选择分开。
#
# **书中位置**：第 15 章第 15.4 节
#
# **先修条件**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %% [markdown]
# <a id="the-question-this-asks-and-why-it-is-not-the-question-the-rest-of-the-case-study-asks"></a>
#
# ## 本节问什么，它与案例其他部分的问题有何区别？
#
# 此案例其余建模笔记本问的是预测问题：根据当前能观测到的信息，对下一期收益的最佳判断是什么？即使所有变量都只不过是其他因素的代理，只要能很好回答这个问题，模型依然有用。预测不必知道关系为什么成立，只要求它继续成立。
#
# 本笔记本问的是：**如果处理变量不同，而其余条件都不变，结果会怎样？** 这是关于干预的判断，强相关或拟合改善都无法直接回答。即使模型能极其准确地用动量预测收益，也可能只是两者都受第三个因素驱动；对于改变动量究竟会带来什么影响，该模型仍可能完全判断错误。
#
# 这种区别决定了怎样使用答案。预测结果凭样本外表现获得一席之地，并按验证夏普与其他配置竞争。因果估计根本不参加这种比较：它不与梯度提升配置竞争，不具备进入回测的资格，也不会进入筛选流程。它回答本章论述所依赖的市场结构问题；把它估对，价值在于对市场机制的解释能够成立。
#
# <a id="what-double-machine-learning-does-about-confounding"></a>
#
# ### 双重机器学习如何处理混杂
#
# 障碍在于动量水平并非随机分配。强动量时期与弱动量时期在波动率、趋势状态和流动性上存在系统性差异，这些差异也会推动收益。仅用处理变量回归结果，会将所有这些影响都归到处理变量头上。
#
# 经典方法是把混杂因素作为控制变量加入模型，但只有在它们与结果之间的关系形状符合模型假设时才有效。双重机器学习用两步放宽这一要求。先分别只用混杂因素预测结果和处理变量，采用不要求线性关系的灵活模型；再根据两侧剩下的部分估计效应，也就是从结果和处理变量中剔除可由混杂因素解释的成分。估计效应之前，两侧都已扣除混杂因素驱动的部分。
#
# 辅助模型的预测采用**交叉拟合**：对某个观测计算残差的模型，训练时从未使用该观测。否则灵活模型容易过拟合自己的训练行，使训练残差过小，并将偏差传递给效应估计；模型越灵活，偏差可能越大。时间隔离把同一思路扩展到时间维度，因为金融面板的相邻行不能像独立截面样本那样处理。
#
# <a id="what-the-refutation-is-for"></a>
#
# ### 为什么需要证伪检验
#
# 因果估计无法像预测那样验证，因为反事实永远无法观测，没有留出的真值可直接评分。所能做的是，在事先知道应当没有效应的数据上运行同一估计器，检查它是否确实得到了无效应的结果。
#
# 这就是分块安慰剂检验。打乱处理变量，破坏它与结果之间的真实联系，再完整运行估计，记录报告的效应。多次重复后，便得到在“处理没有作用”这一原假设下的效应分布，用它来计算所报告的 p 值。
#
# 打乱操作以**块**为单位，不逐行洗牌。块大小有理由成为因果标识的一部分：逐行洗牌会在破坏处理与结果之间关系的同时，也摧毁序列的自相关。在不合理地干净的数据上通过检验，几乎说明不了什么。块长度需要足以保留使真实序列难于分析的依赖关系，安慰剂检验才足够严格。

# %%
# 中文说明
# 估计并登记已配置的外汇因果 DML 规格。
"""Estimate and register the configured FX causal DML specification."""

import polars as pl
import yaml

from case_studies.research import ExecutionTier, causal_supersedes, open_study
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
PRIMARY_LABEL = ""
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
FORCE_RETRAIN = False
# 执行层级由参数明确指定，不能依据是否碰巧启用缩减来推断。按缩减参数推断层级，曾使缩减运行仍然打开并使用案例本身的正式输出目录。WORKSPACE 是另一半：预览需要一个独立的写入位置。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
# 本次运行取代三个标识，每个标签一个。`CausalResult.one` 会将每个标签解析为唯一正式标识，因此除非明确指出替代哪一个，登记表不会接受同一标签的第二个标识。
#
# 这些拟合*修正*了安慰剂检验的块长，改为按处理变量窗口确定块长，而不再按标签缓冲长度确定。此前，2026-08-21 的拟合采用 1/5/21 的块长，测得的安慰剂效应来自已被打乱的数据，其中本应保留的依赖关系已经遭到破坏。这项修正发生在两代之前，本次哈希值的变化另有原因。
#
# 读者刚克隆的仓库没有任何因果记录，`causal_supersedes` 因此不会向尚无旧标识的登记表传入替代声明，读者写入的将是首个标识。必须实际查询登记表来判断，不能仅把默认参数留空，因为 `run-production-notebook.sh` 在无参数覆盖时执行，只在运行时从外部传入的值无法写入相应记录。本次取代旧结果的原因是，分块置换证伪现在比较 HAC t 统计量，不再比较原始效应，因此 CAUSAL_RUNNER_VERSION 发生变化，所有因果标识也随之改变。这里列出的旧行，其 p 值是根据缩小的安慰剂效应计算的。本次应取代这些旧行而非纠正其数值，因为变的是统计量，不是原先的算术。记录读取于 2026-09-10，来自各登记表按标签保存的当前正式标识。
SUPERSEDES_CAUSAL: str = (
    '{"fwd_ret_1d": "22bbd3a1e04c", "fwd_ret_5d": "66e5787d22e8", "fwd_ret_21d": "633664501fda"}'
)

# %% [markdown]
# <a id="resolve-the-estimand-and-analysis-population"></a>
#
# ## 确定目标因果量和分析样本
#
# 只要对折数、样本数、货币对数量或安慰剂检验次数设置了非零上限，本次运行就属于预览。这些限制会记入运行标识，预览结果不计入正式证据。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
# 区分案例声明的全部标签与本次实际拟合的标签。正式运行时两者一致，若 PRIMARY_LABEL 缩小范围则不同。
#
# 这一区别决定如何解读 `SUPERSEDES_CAUSAL`。该声明为每个已声明标签指定一个退役标识，并对照标签集合验证，以便发现拼写错误。如果把哈希附到一个不存在的标签，拟合花费已经产生，登记时才会因找不到退役对象而失败。若改为拿此次运行的标签来验证，所有缩减运行都会失败，因为声明三个标签却只拟合一个，看起来与拼写错误完全一样。对照已声明标签集合，既能发现拼写错误，也允许缩减运行只取实际拟合标签对应的条目。
DECLARED_LABELS = [setup["labels"]["primary"], *setup["labels"].get("variants", [])]
labels = [PRIMARY_LABEL] if PRIMARY_LABEL else list(DECLARED_LABELS)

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
requests = {
    label: study.causal(
        method="dml",
        label=label,
        config_name="dml",
        execution_tier=tier,
        preview_reductions=reductions,
        overrides={},
        supersedes=causal_supersedes(
            study,
            SUPERSEDES_CAUSAL,
            label,
            labels=DECLARED_LABELS,
            execution_tier=tier.value,
        ),
    )
    for label in labels
}
resolutions = {label: request.resolve() for label, request in requests.items()}

# 随机种子取自**已解析的规格**。估计真正依赖的是 `dml.yaml` 的种子，它已进入标识哈希。此前若只把本笔记本的常量传给 `set_global_seeds`，就会出现调了参数而数字不动的情况：即使改了常量，标识依然相同，返回的仍是按配置种子拟合的缓存结果，也不会提示。改用解析值，才能确保本笔记本公布的种子与结果实际采用的种子一致。
RANDOM_SEED = int(resolutions[labels[0]].spec["seed"])
if any(int(resolved.spec["seed"]) != RANDOM_SEED for resolved in resolutions.values()):
    raise RuntimeError(
        "the configured labels resolved to different seeds, so one global seed cannot describe "
        f"them: {sorted({int(r.spec['seed']) for r in resolutions.values()})}"
    )
set_global_seeds(RANDOM_SEED)

computations = {label: resolved.spec["computation"] for label, resolved in resolutions.items()}
computation = computations[labels[0]]

estimand = computation["estimand"]
print(f"Labels: {', '.join(labels)}")
print(f"Treatment: {estimand['treatment']}")
print(f"Confounders: {', '.join(estimand['confounders'])}")
# 显示文字：执行层级：`{tier.value}`
print(f"Execution tier: {tier.value}")
# 显示文字：随机种子（取自解析后的标识）：`{RANDOM_SEED}`
print(f"Seed (from the resolved identity): {RANDOM_SEED}")
for horizon, values in computations.items():
    # 显示文字：`{horizon}`：结果期限 `{values['estimand']['outcome_horizon']}`，允许的最后一个终点 `{values['estimand']['holdout_endpoint_cutoff']}`
    print(
        f"  {horizon}: outcome horizon {values['estimand']['outcome_horizon']}, "
        f"last admissible endpoint {values['estimand']['holdout_endpoint_cutoff']}"
    )

# %% [markdown]
# <a id="inspect-temporal-controls"></a>
#
# ## 检查时间控制
#
# 交叉拟合按完整决策时间戳对观测分组，隔离期至少覆盖结果期限。
#
# 这两项规则是将独立横截面中很直观的原则推广到面板数据。按时间戳分组，会把同一交易日全部货币对放在同一折；若拆开，辅助模型就可能使用另一个货币对在同一交易日的结果来计算当前货币对的残差。隔离期会移除折边界两侧那些结果窗口与边界重叠的行。例如训练期末日对应的 21 个交易日远期收益，在验证初期仍在实现：折边界隔开了决策时点，却没有隔开给这些决策评分的最终结果。
#
# 安慰剂在每个货币对内部置换连续块，而非逐行打乱。相邻行的依赖有两个来源，块长要同时覆盖。其一，标签重叠会在整个结果期限内将各行联系起来；其二，处理变量的构造自身也会引入依赖：`mom_skip_recent` 是从 `t-252` 到 `t-21` 的收益，因此一个取值涵盖 231 个交易日，相邻两个取值有 230 天重叠。`setup.yaml` 中的 `causal.treatment_window` 声明 252，它是单个取值读取的最早价格的滞后，在上述表达式涉及的三个数量中最大。不论如何解读算术，这个长度均覆盖 231 个交易日的依赖。最终块长取该窗口和标签缓冲的较大值。
#
# 下表同时打印实际采用的块长和它必须覆盖的两个尺度，供读者核实。在公开问题 #623 之前，只按标签缓冲选取块长，即 1、5 和 21 个交易日；但处理变量的依赖延续 231 个交易日。这与独立洗牌过于接近，破坏了置换本应保留的依赖，使安慰剂分布变窄，进而令 `refutation_p` 看起来比实际证据更有力。

# %%
pl.DataFrame(
    {
        "label": list(computations),
        "cross_fitting_folds": [c["cv"]["n_folds"] for c in computations.values()],
        "embargo_periods": [c["cv"]["embargo_periods"] for c in computations.values()],
        "fold_unit": [c["cv"]["fold_unit"] for c in computations.values()],
        # 列出块长必须覆盖的两个尺度，以及最终由哪个尺度决定。取值从已解析规格读取，不直接读取 setup.yaml，确保表中反映本次实际使用值。`label_horizon_steps` 是结果期限，决定 HAC 带宽；`label_buffer_steps` 是交叉验证间隔，有意声明得更长。两者不同，都不能单独决定块长。
        "label_buffer_steps": [
            c["refutation"]["label_buffer_steps"] for c in computations.values()
        ],
        "label_horizon_steps": [
            c["refutation"]["label_horizon_steps"] for c in computations.values()
        ],
        "treatment_window_steps": [
            c["refutation"]["treatment_window_steps"] for c in computations.values()
        ],
        "placebo_method": [c["refutation"]["method"] for c in computations.values()],
        "placebo_block_size": [c["refutation"]["block_size"] for c in computations.values()],
        "block_size_basis": [c["refutation"]["block_size_basis"] for c in computations.values()],
        "analysis_rows": [c["analysis_population"]["n_rows"] for c in computations.values()],
        "analysis_timestamps": [
            c["analysis_population"]["n_timestamps"] for c in computations.values()
        ],
        "analysis_key_digest": [
            c["analysis_population"]["key_digest"] for c in computations.values()
        ],
    }
)

# %% [markdown]
# <a id="estimate-or-reload-the-causal-result"></a>
#
# ## 估计或重新加载因果结果
#
# 只有拟合给出有限的效应估计与 HAC 标准误后才会登记。若缺少处理变量、混杂因素或有效分析样本，程序会在写入任何因果行之前失败。

# %% tags=["results"]
results = {}
for label, resolved in resolutions.items():
    result = resolved.run()
    if not result.complete:
        raise RuntimeError(f"the causal result for {label} is incomplete")
    # 比较参与确定标识的计算部分，不拿整份规格比较。`provenance` 记录登记结果的那次运行所用的 Git 提交，因此只要之后有任何新提交，重跑时整份规格比较就会失败。那实际要求“此后未有新提交”，与因果估计本身无关。
    if result.spec["computation"] != resolved.spec["computation"]:
        raise RuntimeError(f"the registered causal computation for {label} differs")
    reloaded = requests[label].resolve().run()
    if reloaded.hash != result.hash:
        raise RuntimeError(f"reloading the causal request for {label} changed its identity")
    results[label] = result

if len({result.hash for result in results.values()}) != len(labels):
    raise RuntimeError("two configured labels resolved to one causal identity")

for label, result in results.items():
    # 显示文字：已登记的因果标识，`{label}`：`{result.hash}`
    print(f"Registered causal identity, {label}: {result.hash}")
# 显示文字：效应估计及其解读见 12_model_analysis。
print("Effect estimates and their interpretation are reported in 12_model_analysis.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 处理变量、混杂因素、时间划分以及证伪设置都是目标因果量定义的一部分。
# - 无效规格会在登记表发生修改前失败。
# - 因果结果与预测检查点、回测候选始终分开。
