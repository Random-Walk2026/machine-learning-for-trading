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
# <a id="causal-inference-library-decision-guide"></a>
#
# # 因果推断工具库选择指南
#
# **第 15 章：使用机器学习估计因果效应**
# **Docker 镜像**：`ml4t`
# **对应章节**：方法选择指南见第 15.1 节（表 15.1）
#
# <a id="purpose"></a>
#
# ## 目的
# 第 15 章使用五个 Python 库，它们各自回答不同的问题。本笔记本说明怎样根据因果问题选择工具，并展示各库的 API：处理变量、结果变量、控制变量和因果图应分别传给哪些接口。
#
# <a id="why-the-estimates-below-are-not-a-benchmark"></a>
#
# ## 为什么下文的估计结果不能用来给工具排名
#
# 多种库都会使用同一份合成样本，因此读者很容易想到按结果排名。以下四项差异使这种比较无法成立：
#
# 1. **问题不同。** 效应估计（EconML、DoWhy、CausalML）从给定的因果结构出发，量化效应。结构发现（Tigramite、causal-learn）从数据出发，提出可能的结构。
# 2. **处理变量类型不同。** EconML 和 DoWhy 可以直接处理连续处理变量，CausalML 主要针对二元或离散干预。
# 3. **估计目标不同。** **估计目标**是分析旨在度量的量。为使用 CausalML 将连续处理二元化，会把估计目标由边际效应改为高、低两组之间的差异。
# 4. **假设不同。** 每个库对数据生成过程应如何描述、有哪些混杂尚待处理，有不同的要求。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - LO1：为一个因果问题选取能够回答它的工具库。
# - LO2：将表 15.1 的选择指南应用于自己的问题。
# - LO3：读懂各个 API 的输入要求，并确定哪个参数用于传入控制变量。
# - LO4：区分效应估计与结构发现。
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **上游**：无（使用数据生成过程已知的合成数据）。
# - **下游**：各工具在后续笔记本中有各自的示例。
#   - EconML：[`03_econml_dml`](03_econml_dml.ipynb)、[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb)
#   - DoWhy：[`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)
#   - BSTS：[`06_fed_announcement_bsts`](06_fed_announcement_bsts.ipynb)
#   - Tigramite：[`07_tigramite_time_series`](07_tigramite_time_series.ipynb)
#   - causal-learn：[`08_neural_causal_discovery`](08_neural_causal_discovery.ipynb)
#
# <a id="libraries-covered"></a>
#
# ## 涉及的工具库
# **效应估计**，使用给定的因果结构：
# 1. **EconML**（Microsoft）：使用双重机器学习（DML）及元学习器，处理连续或二元处理变量。
# 2. **DoWhy**（Microsoft／Amazon）：显式建图、识别因果效应、反驳检验。
#
# **结构发现**，提出候选因果图：
# 3. **Tigramite**：对时间序列应用 PCMCI。
# 4. **causal-learn**（CMU）：通过 PC、FCI、GES、LiNGAM 及 Granger 方法分析同期和滞后结构。
#
# **另有提及**：CausalML（二元处理，本章没有使用）；tfp-causalimpact（用于事件研究的贝叶斯结构时间序列，见 `06_fed_announcement_bsts`）。
#
# **前置条件**：无。
#
# <a id="causal-design-contract"></a>
#
# ## 因果分析设计
#
# | 要素 | 本笔记本的设定 |
# |---|---|
# | 观测单位 | 一条合成观测（按已知数据生成过程产生的 1,000 条独立同分布记录之一） |
# | 处理变量 | `momentum`（连续），部分由 `volatility` 和 `regime` 驱动 |
# | 结果变量 | `returns`（连续），由处理和混杂因素驱动；真实平均处理效应（ATE）在下文赋给 `TRUE_ATE` |
# | 控制变量（EconML 的 W） | `volatility`、`regime`，两者都会混杂处理与结果之间的关系 |
# | 效应修饰变量（X） | 无。这里的目标是常数 ATE；`04_dml_crypto_regime` 使用 X 描述不同市场状态下的效应异质性 |
# | 识别假设 | 合成数据生成过程完全可观测，设计上不存在未观测混杂 |
# | 主要失效情形 | 因果识别方面无。本例是检查 API 能否正常运行，并非实证研究发现 |

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 因果推断工具库选择指南：根据自己的问题选择合适的因果分析库。
"""Causal Inference Library Decision Guide - choose the right causal library for your problem."""

import warnings
from importlib.metadata import PackageNotFoundError, version

import networkx as nx
import numpy as np
import pandas as pd

from utils.reproducibility import set_global_seeds

# 按警告类别和模块分别过滤两条由第三方库在导入时发出的警告：DoWhy 0.14 编译的正则表达式与文档字符串带有未转义的反斜杠；pydot 调用了 pyparsing 已经更名的方法。收敛与数值警告仍会显示。
warnings.filterwarnings("ignore", category=SyntaxWarning, module=".*dowhy")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pydot")

# networkx 3.x 删除了 nx.algorithms.d_separated，但 DoWhy 0.14 仍会调用它。导入 DoWhy 前，将更名后的替代函数绑定到旧名称。
if not hasattr(nx.algorithms, "d_separated"):
    nx.algorithms.d_separated = nx.d_separation.is_d_separator


# %% tags=["parameters"]
# 实际运行的默认参数，持续集成时由 Papermill 注入覆盖值
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

# %% [markdown]
# <a id="check-library-availability"></a>
#
# ## 检查库是否可用
#
# 能成功导入即视为可用。版本号从已安装发行包的元数据中读取，因为这五个包中有三个没有对外提供版本属性。

# %%
lib_checks = [
    ("EconML", "econml", "econml"),
    ("DoWhy", "dowhy", "dowhy"),
    ("CausalML", "causalml", "causalml"),
    ("Tigramite", "tigramite", "tigramite"),
    ("causal-learn", "causallearn", "causal-learn"),
]

libraries = {}
for name, module_name, dist_name in lib_checks:
    try:
        __import__(module_name)
    except ImportError:
        libraries[name] = None
        continue
    try:
        libraries[name] = version(dist_name)
    except PackageNotFoundError:
        libraries[name] = "installed"

status_df = pd.DataFrame(
    [
        {"Library": k, "Version": v or "not installed", "Available": v is not None}
        for k, v in libraries.items()
    ]
).set_index("Library")
status_df

# %% [markdown]
# <a id="generate-common-demonstration-data"></a>
#
# ## 生成通用演示数据
#
# 所有工具均使用同一份合成数据，以便并排比较 API 调用。`volatility` 和 `regime` 既影响处理也影响结果，因此两者都是混杂因素。若直接用 `momentum` 回归 `returns` 而不作调整，估到的关系会把它们的作用与处理本身的作用混在一起。

# %%
n = 1000

# 混杂因素
volatility = rng.exponential(0.02, n)
regime = rng.binomial(1, 0.6, n)

# 处理变量（动量），受混杂因素影响
momentum = 0.5 * regime - 2 * volatility + rng.normal(0, 0.1, n)

# 结果变量（收益），取决于混杂因素和处理变量
TRUE_ATE = 0.02  # 动量的系数，下文各估计器共同针对的目标
returns = TRUE_ATE * momentum + 0.1 * regime - 3 * volatility + rng.normal(0, 0.02, n)

df = pd.DataFrame(
    {
        "momentum": momentum,
        "returns": returns,
        "volatility": volatility,
        "regime": regime,
    }
)

# 显示文字：测试数据：`{df.shape[0]:,}` 条观测，真实 ATE = `{TRUE_ATE}`
print(f"Test data: {df.shape[0]:,} obs, true ATE = {TRUE_ATE}")
df.head()

# %% [markdown]
# 处理变量自身的独立变动很少：剔除 `volatility` 和 `regime` 的影响之后，`momentum` 剩下的只有它自身的噪声项。决定这些估计器能多精确地衡量 ATE 的是这部分变动，而非效应大小本身，所以后面的每个估计都附有区间。

# %% [markdown]
# <a id="1-econml-microsoft"></a>
#
# ## 1. EconML（Microsoft）
#
# EconML 实现**双重机器学习**（DML）：一个模型根据控制变量预测结果，另一个根据控制变量预测处理，再用两者各自剩余的部分估计处理效应。它既能接受连续处理，也能接受二元处理，还能建模异质性效应，适合回答效应有多大、又会如何变化的问题。
#
# 当调整集已知，但尚未将因果图明确画出时，可以使用它。

# %%
if libraries["EconML"]:
    from econml.dml import LinearDML
    from sklearn.ensemble import GradientBoostingRegressor

    Y = df["returns"].to_numpy()
    T = df["momentum"].to_numpy()
    W = df[["volatility", "regime"]].to_numpy()  # 用于残差化的控制变量

    dml = LinearDML(
        model_y=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
        model_t=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
        cv=3,
        random_state=SEED,
    )
    dml.fit(Y, T, W=W)

    econml_ate = float(dml.ate())
    econml_lo, econml_hi = (float(b) for b in dml.ate_interval(alpha=0.05))
    # 显示文字：EconML 的 ATE：`{econml_ate:.6f}`，95% 置信区间 [`{econml_lo:.6f}`，`{econml_hi:.6f}`]
    print(f"EconML ATE: {econml_ate:.6f}  95% CI [{econml_lo:.6f}, {econml_hi:.6f}]")
else:
    econml_ate = econml_lo = econml_hi = None
    # 显示文字：EconML 不可用
    print("EconML not available")

# %% [markdown]
# 在 EconML 的 DML 接口中，混杂因素应传给 `W`，即用于残差化的控制变量。`X` 则是描述处理效应异质性的效应修饰变量。若只求一个调整后的 ATE，这一区别不影响答案；但只要改问效应是否随市场状态而异，两者就不能混用。`04_dml_crypto_regime` 展示了 `X` 的这种用法。
#
# `cv=3` 随机切分样本。在本例中，每一行按设计独立同分布，因此这种做法成立。时间序列则必须遵守先后顺序，否则结果模型会学习到未来的信息；`03_econml_dml` 因而采用前向滚动切分。

# %% [markdown]
# <a id="2-dowhy-microsoftamazon"></a>
#
# ## 2. DoWhy（Microsoft／Amazon）
#
# DoWhy 要求先给出因果图，从图中推导估计目标，然后才开始估计。把图明确写出来的意义在于，调整集由声明的假设推得，无须任意选择；反驳检验也由此有了可以施加扰动的对象。
#
# 当假设需要清楚可见且能够检验时，适合使用它；研究场景中大多如此。

# %%
if libraries["DoWhy"]:
    from dowhy import CausalModel

    # 指定因果图
    causal_graph = """
    digraph {
        volatility -> momentum;
        volatility -> returns;
        regime -> momentum;
        regime -> returns;
        momentum -> returns;
    }
    """

    model = CausalModel(
        data=df,
        treatment="momentum",
        outcome="returns",
        graph=causal_graph,
    )

    identified_estimand = model.identify_effect()
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
    )

    dowhy_ate = float(estimate.value)
    dowhy_lo, dowhy_hi = (float(b) for b in np.asarray(estimate.get_confidence_intervals()).ravel())
    # 显示文字：DoWhy 的 ATE：`{dowhy_ate:.6f}`，95% 置信区间 [`{dowhy_lo:.6f}`，`{dowhy_hi:.6f}`]
    print(f"DoWhy ATE: {dowhy_ate:.6f}  95% CI [{dowhy_lo:.6f}, {dowhy_hi:.6f}]")
else:
    dowhy_ate = dowhy_lo = dowhy_hi = None
    # 显示文字：DoWhy 不可用
    print("DoWhy not available")

# %% [markdown]
# <a id="estimand-vs-estimator"></a>
#
# ### 估计目标与估计器
#
# **估计目标**是研究要度量的量，**估计器**是据此计算数值的程序。两个库给出的数字不同，可能是各用不同估计器衡量同一目标，也可能是衡量的目标本就不同。只有前一种情况才涉及准确性比较。
#
# | 估计目标 | 含义 | 工具库 |
# |---|---|---|
# | $E[Y \mid do(T = t+1)] - E[Y \mid do(T = t)]$ | 连续处理的边际效应 | EconML、DoWhy |
# | $E[Y \mid do(T = 1)] - E[Y \mid do(T = 0)]$ | 二元处理效应，高组相对低组 | CausalML |
#
# 如果手头的数据无法识别估计目标，再换估计器也无法恢复它。在含有混杂的比较上拟合灵活模型，能得到一个看似精确却答非所问的结果。

# %% [markdown]
# <a id="3-other-libraries-referenced-in-the-chapter"></a>
#
# ## 3. 本章提及的其他库
#
# **CausalML**（Uber）使用 S、T、X、R 元学习器估计增益（uplift），对实验与营销中常见的二元或离散干预支持最好。该库也能处理连续处理变量，但这并非其主要应用方向。第 15 章侧重连续处理与事件研究，因此选择指南列出了 CausalML，但没有给出配套实例。增益建模见 [CausalML 文档](https://causalml.readthedocs.io/)。
#
# **tfp-causalimpact** 拟合贝叶斯结构时间序列模型，需要事件发生前的一段结果序列来构建反事实。本例的横截面样本没有提供这样的序列。`06_fed_announcement_bsts` 使用该库分析一次美联储公告。

# %% [markdown]
# <a id="4-library-comparison-summary"></a>
#
# ## 4. 工具库比较汇总
#
# 下表列出本章提及的所有库以及各自使用的位置。


# %%
def build_library_comparison():
    # 中文说明
    # 生成工具库比较表，展示第 15 章各方法的覆盖情况。
    """Build library comparison table showing Chapter 15 coverage."""
    comparison_data = [
        {
            "Library": "EconML",
            "Use": "Effect estimation",
            "Treatment": "Continuous/Binary",
            "Key Feature": "DML, metalearners",
            "Notebook": "03_econml_dml, 04_dml_crypto_regime",
        },
        {
            "Library": "DoWhy",
            "Use": "Effect estimation",
            "Treatment": "Continuous/Binary",
            "Key Feature": "Graph, identification, refutation",
            "Notebook": "02_dowhy_causal_graph",
        },
        {
            "Library": "CausalML",
            "Use": "Uplift/CATE",
            "Treatment": "Binary/discrete (focus)",
            "Key Feature": "S/T/X/R learners",
            "Notebook": "(not used in this chapter)",
        },
        {
            "Library": "tfp-causalimpact",
            "Use": "Event study",
            "Treatment": "Binary event",
            "Key Feature": "BSTS counterfactual",
            "Notebook": "06_fed_announcement_bsts",
        },
        {
            "Library": "Tigramite",
            "Use": "Time-series discovery",
            "Treatment": "N/A",
            "Key Feature": "PCMCI",
            "Notebook": "07_tigramite_time_series",
        },
        {
            "Library": "causal-learn",
            "Use": "Discovery",
            "Treatment": "N/A",
            "Key Feature": "PC, FCI, GES, LiNGAM, Granger",
            "Notebook": "08_neural_causal_discovery",
        },
    ]
    return pd.DataFrame(comparison_data).set_index("Library")


comparison_df = build_library_comparison()
comparison_df

# %% [markdown]
# Tigramite 和 causal-learn 从数据中学习图结构；EconML 和 DoWhy 在确定了图结构或调整集后量化效应。因此，结构发现先于效应估计，不能取代后者。其输出是一组有待检验的假设，尚不是可以直接采信的结构。
#
# 本章有两种结构发现相关方法没有直接调用对应的库函数。NOTEARS 通过带可微无环约束的连续优化学习同期图，由 `08_neural_causal_discovery` 依据 Zheng 等（2018）直接实现，causal-learn 并未提供该算法。Granger 因果关系在该笔记本中用作预测基准。causal-learn 提供的是 VAR-LiNGAM 拟合，可利用非高斯残差恢复滞后及同期结构。

# %% [markdown]
# <a id="5-selection-guide"></a>
#
# ## 5. 选择指南
#
# 下表重列第 15.1 节的方法选择。先问是否已知因果图，因为这决定了要做效应估计还是结构发现。
#
# | 图是否已知 | 处理类型 | 方法 | 工具库 |
# |---|---|---|---|
# | 是 | 二元或连续 | 后门调整 | DoWhy |
# | 是 | 连续 | DML | EconML |
# | 是 | 某一时点的二元事件 | BSTS | tfp-causalimpact |
# | 是 | 二元或离散，估计增益 | 元学习器 | CausalML |
# | 否 | 不适用 | PCMCI | Tigramite |
# | 否 | 不适用 | VAR-LiNGAM | causal-learn |
# | 否 | 不适用 | NOTEARS | 在 `08_neural_causal_discovery` 中实现 |
#
# 表的上半部分：DoWhy 和 EconML 都需要能识别效应的调整集，差别在于如何提供。DoWhy 接收因果图，由图推导调整集；EconML 直接接收控制变量，并用机器学习模型拟合。两者都绕不开识别假设。缺乏因果图意味着应先考虑结构发现，并不构成偏好某一个估计器的理由。
#
# 表的下半部分：区分的是同期结构与滞后结构，而非横截面数据与时间序列。PCMCI 和 VAR-LiNGAM 都分析时间滞后依赖，`08_neural_causal_discovery` 在同一资产范围上运行这两种方法。NOTEARS 则面向单个横截面内的结构。

# %% [markdown]
# <a id="6-effect-estimates-and-what-they-support"></a>
#
# ## 6. 效应估计以及能够支持的结论
#
# 这里 EconML 和 DoWhy 针对同一个估计目标，因此相互之间以及与已知真实 ATE 之间均可比较。每个估计值都附有置信区间，最后一列记录区间是否覆盖真值。

# %%
rows = [
    {
        "Method": "True ATE",
        "Estimate": TRUE_ATE,
        "95% CI": "-",
        "Abs. error": 0.0,
        "Covers true ATE": "-",
    }
]
if econml_ate is not None:
    rows.append(
        {
            "Method": "EconML (DML)",
            "Estimate": econml_ate,
            "95% CI": f"[{econml_lo:.4f}, {econml_hi:.4f}]",
            "Abs. error": abs(econml_ate - TRUE_ATE),
            "Covers true ATE": bool(econml_lo <= TRUE_ATE <= econml_hi),
        }
    )
if dowhy_ate is not None:
    rows.append(
        {
            "Method": "DoWhy (Backdoor)",
            "Estimate": dowhy_ate,
            "95% CI": f"[{dowhy_lo:.4f}, {dowhy_hi:.4f}]",
            "Abs. error": abs(dowhy_ate - TRUE_ATE),
            "Covers true ATE": bool(dowhy_lo <= TRUE_ATE <= dowhy_hi),
        }
    )

estimates_df = pd.DataFrame(rows).set_index("Method")
estimates_df

# %% [markdown]
# 先看覆盖列，再看误差列。绝对误差同时反映抽样噪声和偏差，单次估计无法区分二者。因此，估计值与真实 ATE 之间的差距本身不能证明调整失败。置信区间反映估计器对自身精度的判断。只要区间覆盖真值，无论点估计离真值有多远，该估计都与真值相容。一次未覆盖也不能推出相反的结论。即使调整完全正确，设计覆盖率为二十分之十九的区间仍可能在某次抽样中漏掉真值。单次未覆盖本身说明不了什么。判断区间的实际覆盖率是否符合设计值需要重复抽样，而本笔记本只抽取了一个样本。
#
# 这两行结果最多只能说明各自的区间在这一次抽样中是否覆盖真值。两种估计使用相同的 1,000 条观测，误差会随之共同变动，无法凭一次抽样给方法排名。如果先将处理变量二元化，再用 CausalML 估计，所回答的就是另一个问题。所得数值无法与这里的估计直接比较，因此表中没有列出。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="choosing-a-library"></a>
#
# ### 选择工具库
#
# 1. **根据研究问题选择方法类别。** 在给定结构下估计效应，可用 EconML、DoWhy、CausalML；发现结构，可用 Tigramite、causal-learn。
# 2. **根据处理类型选择类别内的工具。** 连续处理可用 EconML DML 或 DoWhy。二元或离散处理的增益分析可用 CausalML 或 EconML。具有明确发生日期的单一事件可用 BSTS。
# 3. **根据数据结构选择发现方法。** 多元时间序列中的滞后依赖可用 PCMCI 或 VAR-LiNGAM；横截面内的同期结构可用 NOTEARS。
#
# <a id="methodological-notes"></a>
#
# ### 方法说明
#
# - **不同的估计目标不能直接比较。** 连续处理变量的 ATE 与将处理二元化后得到的增益估计回答不同的问题。
# - **先发现结构，再估计效应。** 发现的图是一项假设，前一步出现的错误会传递给后续估计器。
# - **两者可以结合。** 常见做法是用 DoWhy 指定因果图，再用 EconML 估计效应；DoWhy 可以直接调用 EconML 估计器。
#
# <a id="going-deeper"></a>
#
# ### 进一步学习
#
# 本笔记本展示的是 API 的调用形式。后续笔记本补上时间切分、考虑面板结构的标准误、反驳检验及敏感性分析。
# - **DML**：[`03_econml_dml`](03_econml_dml.ipynb)、[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb)
# - **BSTS 事件研究**：[`06_fed_announcement_bsts`](06_fed_announcement_bsts.ipynb)
# - **DoWhy 反驳检验**：[`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)
# - **时间序列结构发现**：[`07_tigramite_time_series`](07_tigramite_time_series.ipynb)
# - **NOTEARS 与 VAR-LiNGAM**：[`08_neural_causal_discovery`](08_neural_causal_discovery.ipynb)
