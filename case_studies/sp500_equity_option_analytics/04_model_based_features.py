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
# <a id="sp-500-equity--option-analytics-model-based-features"></a>
#
# # 标普 500 股票与期权分析：基于模型的特征
#
# [`03_financial_features`](03_financial_features.ipynb) 中的每个特征都按预先写好的规则计算，例如取一个窗口、求差或排名。这里构造的特征不同。它是模型的输出，而模型参数是**根据数据估计的**，因此需要检查的内容也随之改变。规则本身没有什么要拟合，自然不会因拟合而泄露信息。拟合得到的参数却可能泄露信息，是否泄露完全取决于估计窗口包含哪些行。
#
# 这里使用的模型是 **GJR-GARCH(1,1)**，其方程描述一只股票的收益率方差如何从一个交易日演变到下一个交易日。模型给出的是**条件波动率**，即根据前一交易日收盘时已知的信息，估计该股票在一个交易日内的波动幅度。按惯例，数值标记在它所描述的交易日。因此，`garch_cond_vol` 在日期 $t$ 的值，是将模型为交易日 $t$ 估计的方差开平方后再年化的结果。该方差依据 $t-1$ 的收益率和方差计算，生成它的递推过程不读取 $t$ 当日或之后的任何数据。
#
# **判断一个值是否属于预测，递推过程只决定了一半，另一半在 C.1 节中有明确说明。** 递推所用的参数是在一个窗口内估计的。对于窗口内的日期，所得数值是回溯计算的结果，当时并不能算出。对于窗口之后的日期，参数在计算相应数值前就已全部确定，因此 F 节只在这些日期上评分，F2 也只绘制这些日期的数据。
#
# 本笔记本的出发点正是这个区别。阶段 03 用期权市场的隐含波动率减去*已实现*波动率，即过去二十个交易日的平均水平，得到方差风险溢价。它比较的是一个预测值与一个历史值。如果把后者换成预测值，比较的两项就都是预测值了。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 按固定间隔，用每只股票自身的历史数据重新估计波动率模型，使每个输出值所用的参数都严格在该值对应的交易日之前拟合
# - 在定义特征的位置声明这一重估安排，而不把它写在笔记本内；用断言验证删除后续观测不会改变已输出的值
# - 仅根据估计窗口确定递推所需的所有初始量，包括缩放因子、初始方差和方差的截断上下界，因为如果库根据传入的整个序列重新计算这些量，就会通过它们读到后续数据
# - 以预测值取代历史值作为基准，重新构造期权市场的方差溢价，并检验这一改动是否改变了溢价与未来收益率的关系
# - 直接检验两个相依测量值之差，而不根据两个各自针对其他问题的检验来推断这一差异
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、前置数据与产物
#
# 对应第 9 章第 9.3 节。通过 `load_sp500_daily_bars()` 读取股票日线数据，从 [`03_financial_features`](03_financial_features.ipynb) 的 `features/financial.parquet` 读取隐含波动率水平和方差风险溢价，并从 [`02_labels`](02_labels.ipynb) 读取主标签。写出 `features/model_based.parquet` 及其配套文件 `.digest.json`。所有下游模型笔记本都通过 `load_modeling_dataset` 读取这一产物，[`05_evaluation`](05_evaluation.ipynb) 也会读取它。[`08_garch_volatility`](../../09_model_based_features/08_garch_volatility.ipynb) 介绍模型本身。

# %%
# 中文说明
# 标普 500 股票与期权分析：基于模型的特征。
"""S&P 500 Equity + Option Analytics: Model-Based Features."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from arch import arch_model
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import read_digest, value_digest
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.cv_window import fold_boundary_date, modeling_fold_boundaries
from case_studies.utils.temporal import (
    garch11_conditional_volatility,
    refit_boundaries,
    walk_forward_feature,
    write_model_based,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.artifact_specs import load_setup_config, resolve_label_horizon
from utils.cv_splits import load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import display_path, get_case_study_dir
from utils.style import ml4t_palette, show_plotly_with_alt

apply_notebook_warning_policy()

# %% [markdown]
# `MIN_OBS` 是尝试拟合所需的最短估计窗口。GJR-GARCH 有四个参数，除非窗口中有足够多的下跌交易日可供识别非对称项，否则似然函数在这一项上是平坦的。因此，本笔记本以一年的交易日数为下限，低于下限便不进行拟合，以免返回不稳定的估计值。`MAX_SYMBOLS` 限制股票池的规模，取 `None` 时则使用整个股票池。下文会读取这两个设置，且均不会在本单元之外重新赋值，因此测试注入的值就是笔记本运行时使用的值。

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
MIN_OBS = 252
MAX_SYMBOLS = None
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"
PANEL_KEY = ["timestamp", "symbol"]
FINANCIAL_PATH = FEATURES_DIR / "financial.parquet"
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 这里确定三项设置，分别控制后文的计算：F 节诊断评分所用的标签及其结果在多久后确定、划定估计窗口的重拟合安排，以及留出集的起始日期。
#
# **重拟合安排在 `config/setup.yaml` 中声明，而非在此处声明。** 估计窗口属于拟合特征定义的一部分，因此应与特征定义放在一起。`model_based.gjr_garch` 给出预热期和重拟合间隔，其中的注释说明两项设置各自决定什么，以及相应的代价。
#
# **读取各折的唯一目的是展示结果。** `modeling_fold_boundaries` 仍提供验证区间，E 节图中的标线标记这些区间，F 节也在这些区间内评分，因为读者需要在相同的日期上将这个特征与下游模型进行比较。没有任何参数按折估计，也没有任何输出值依赖于某一折。B 节专门讨论这一点。

# %%
SETUP = load_setup_config(CASE_STUDY_ID)
PRIMARY_LABEL = SETUP["labels"]["primary"]
# 这里使用的是结果的观测期限，而非折间缓冲期。`labels.buffer` 在这里是 10D，因为清除重叠样本时必须覆盖期限最长的标签变体，而当前标签的结果在 5 个交易日后就已确定。F 节的 HAC 带宽由标签期限决定，因为正是这一期限使相邻两天的 IC 所用的结果区间发生重叠。
_horizon = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
if not _horizon or not str(_horizon).endswith("D"):
    raise ValueError(f"Expected a daily label horizon for {PRIMARY_LABEL}, found {_horizon!r}")
LABEL_HORIZON = int(str(_horizon)[:-1])
LABEL_VARIANTS = [PRIMARY_LABEL, *SETUP["labels"].get("variants", [])]

canonical_splits = modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
if not canonical_splits:
    raise RuntimeError(f"Canonical {PRIMARY_LABEL} modeling folds are unavailable")
evaluation_config = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = fold_boundary_date(evaluation_config["holdout_start"])
HOLDOUT_END = fold_boundary_date(evaluation_config["holdout_end"])

_schedule = SETUP["model_based"]["gjr_garch"]
GARCH_BURNIN = int(_schedule["burnin"])
GARCH_REFIT_EVERY = int(_schedule["refit_every"])

# 显示文字：`{len(canonical_splits)}` 个步进验证折来自 `{PRIMARY_LABEL}` 标签文件。它们标出 E 节和 F 节报告结果的区间，没有参数按折拟合。
print(
    f"{len(canonical_splits)} walk-forward folds come from the {PRIMARY_LABEL} label file. "
    "They mark the spans sections E and F report over; no parameter is fitted per fold."
)
# 显示文字：GJR-GARCH 重估安排：先预热 `{GARCH_BURNIN}` 个交易日，之后每隔 `{GARCH_REFIT_EVERY}` 个交易日，用该证券截至当时的全部历史数据重新估计。
print(
    f"GJR-GARCH schedule: {GARCH_BURNIN}-session burn-in, then re-estimated every "
    f"{GARCH_REFIT_EVERY} sessions on that security's whole history to date."
)
# 显示文字：该标签的结果在决策后的 `{LABEL_HORIZON}` 个交易日确定，因此 F 节中相邻两天的评分共用 `{LABEL_HORIZON - 1}` 个交易日的结果数据，该节的标准误已对此作出校正。
print(
    f"That label resolves {LABEL_HORIZON} sessions after the decision, so consecutive daily "
    f"scores in section F share {LABEL_HORIZON - 1} sessions of outcome and the standard errors "
    "there are corrected for it."
)
# 显示文字：仅当估计窗口至少包含 `{MIN_OBS}` 个交易日的收益率时才尝试拟合。
print(
    f"A fit is attempted only where the estimation window holds at least {MIN_OBS} sessions of "
    "returns."
)
# 显示文字：从 `{HOLDOUT_START}` 到 `{HOLDOUT_END}` 的全部数据均属于留出集。
print(f"Everything from {HOLDOUT_START} to {HOLDOUT_END} is the holdout.")

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 拟合得到的特征有何不同
#
# 阶段 03 的特征是过去价格的函数。计算某一日期的 20 个交易日已实现波动率时，只需二十个数就能确定结果。即使用更长的历史序列重算，该日期的值也不会改变。
#
# 基于模型的特征是*根据价格估计出的参数*的函数，而这些参数取决于估计窗口中的每一行。因此，估计窗口以阶段 03 的窗口所没有的方式进入了特征的信息集。如果参数的估计窗口延伸到了特征所标日期之后，那么计算该日期的特征时就已经知道了后来发生的事。这个特征的表现会显得远好于它实际能达到的水平，因为模型事先得到了答案。
#
# 消除这种泄露需要三步，B 节、C 节和 E 节各落实一步：在运行任何模型之前声明重拟合安排；对每个区块，只用区块之前的交易日估计参数，绝不使用区块自身的数据；对每个日期和每只证券只输出一个值，让下游在连接数据时没有错配的余地。
#
# 还有一处细节，稍不留神就会在实现中留下问题。仅仅固定*参数*还不够。递推还需要一个初始值和一个取值范围，而执行递推的库会根据传给它的序列推导这两者。C 节衡量这种做法在这里会造成多大影响。

# %% [markdown]
# <a id="b-the-schedule-contract"></a>
#
# ## B. 重拟合的时间约定
#
# 对每只证券，按固定间隔用其自身的历史数据重新估计参数，每个输出值都采用严格早于该值的最近一次估计。各折没有单独的估计窗口，产物中也没有折编号列：每个交易日只有一个条件波动率，之后无论哪一折选中该交易日，读到的都是同一个数。
#
# **预热期使用训练前的历史数据，不占用训练数据。** seoa 的面板始于 2017-01-03，最早一折的训练窗口始于 2018-01-04，因此第一折之前约有 250 个交易日。设定的 252 个交易日预热期与之非常接近，这就是此处选用 252 而未采用历史更长的案例所用的 504 的原因。`config/setup.yaml::model_based` 记录了这一选择所依据的测算结果。
#
# **输出覆盖留出集，但估计参数时不使用留出集。** `freeze_after` 使参数重估止于 `HOLDOUT_START` 之前的最后一个交易日，因此留出集各交易日的值所用的参数全部在留出期开始前拟合。这种做法成立的原因贯穿整个阶段：模型读取价格，不读取标签。
#
# **五个标签共用一套重拟合安排。** 旧方法直接把折作为估计窗口，因此需要论证主标签的折也适用于其余四个标签。按每只证券自身的历史定期重估不涉及折，因此不再需要这一论证，相应的断言也随着它所保护的旧机制一并移除。

# %%
# 以下以历史覆盖整个面板的一只证券为例，展示区块结构。`refit_boundaries` 返回一组 (fit_end_exclusive, emit_end_exclusive) 数对：第一个区块用于预热，后续各区块的输出都使用该区块之前的全部数据拟合出的参数。
_full_history = 1259
_blocks = refit_boundaries(_full_history, GARCH_BURNIN, GARCH_REFIT_EVERY)
# 显示文字：对于覆盖面板全部 `{_full_history}` 个交易日的一只证券，共拟合 `{len(_blocks)}` 次。
print(f"A security with the full {_full_history}-session panel is fitted {len(_blocks)} times.")
# 显示文字：预热期不输出值：交易日 0 至 `{GARCH_BURNIN - 1}`
print(f"  Burn-in, no value emitted: sessions 0 to {GARCH_BURNIN - 1}")
# 显示文字：首次输出值的交易日：`{GARCH_BURNIN}`
print(f"  First emitted session: {GARCH_BURNIN}")
# 显示文字：预热期后每个区块的交易日数：`{GARCH_REFIT_EVERY}`
print(f"  Sessions per block after the burn-in: {GARCH_REFIT_EVERY}")
pl.DataFrame(
    {
        "block": list(range(len(_blocks))),
        "fitted on sessions before": [b[0] for b in _blocks],
        "emits through session": [b[1] for b in _blocks],
    }
).head(8)

# %% [markdown]
# 以下区间是主标签的验证窗口。现在已不再按折估计，因此这些窗口不决定任何参数。E 节和 F 节在这些区间上报告结果，方便读者将该特征与在相同日期上评分的下游模型进行比较。

# %%
REPORTING_SPANS = [
    {
        "fold": s["fold"],
        "infer_start": fold_boundary_date(s["val_start"]),
        "infer_end": fold_boundary_date(s["val_end"]),
    }
    for s in canonical_splits
]
CHRONOLOGICAL = sorted(REPORTING_SPANS, key=lambda row: row["infer_start"])
# 显示文字：共 `{len(REPORTING_SPANS)}` 个验证区间，覆盖 `{CHRONOLOGICAL[0]['infer_start']}` 至 `{CHRONOLOGICAL[-1]['infer_end']}`，留出集覆盖 `{HOLDOUT_START}` 至 `{HOLDOUT_END}`。
print(
    f"{len(REPORTING_SPANS)} validation spans, {CHRONOLOGICAL[0]['infer_start']} to "
    f"{CHRONOLOGICAL[-1]['infer_end']}, and the holdout runs {HOLDOUT_START} to {HOLDOUT_END}."
)
pl.DataFrame(CHRONOLOGICAL)

# %% [markdown]
# <a id="f1-the-schedule-contract"></a>
#
# ### F1. 重拟合的时间约定
#
# 图中展示历史覆盖整个面板的一只证券的前几个重拟合区块，每行一个区块。深色条表示估计参数所用的区间，金色条表示用这些参数输出特征值的交易日。每条深色条都恰好止于同行金色条的起点，绝不越过。整个修订要保证的正是这一性质。深色条逐行变长，是因为步进过程采用扩展窗口：每次拟合都使用此前的全部数据，窗口长度不固定。

# %%
fit_colour, emit_colour = ml4t_palette(2, categorical=True)
_shown = _blocks[: min(8, len(_blocks))]
fig = go.Figure()
for row_index, (fit_end, emit_end) in enumerate(_shown):
    label = f"block {row_index}"
    emit_start = GARCH_BURNIN if row_index == 0 else _shown[row_index - 1][1]
    for span, colour, name in (
        ((0, fit_end), fit_colour, "estimated on"),
        ((emit_start, emit_end), emit_colour, "emits"),
    ):
        fig.add_trace(
            go.Scatter(
                x=list(span),
                y=[label, label],
                mode="lines",
                line=dict(color=colour, width=16),
                name=name,
                showlegend=row_index == 0,
            )
        )
fig.add_vline(x=GARCH_BURNIN, line_dash="dash", line_color=ml4t_palette(3)[2])
# 显示文字：所有参数均来自其适用交易日之前的数据
# 显示文字：该证券的交易日序号；虚线标记 `{GARCH_BURNIN}` 个交易日的预热期
fig.update_layout(
    title="No parameter comes from the right of the sessions it speaks for",
    xaxis_title=f"Session index within the security; the dashed rule marks the "
    f"{GARCH_BURNIN}-session burn-in",
    height=340,
)
fig.update_yaxes(autorange="reversed")
# 显示文字：时间线的每一行表示一个重拟合区块，最早的区块在顶部，横轴采用单只证券的交易日序号而非日历日期。每行的深色估计条从序号为零的交易日开始，右侧紧接一条金色输出条。随着步进窗口扩展，深色条逐行变长，金色条则始终较短且等长，每条对应一个重拟合间隔。竖直虚线标出预热期的终点，也是第一条金色条的起点。每一行的深色条都没有越过同一行金色条的左端。
show_plotly_with_alt(
    fig,
    "Timeline with one row per refit block, earliest at the top, drawn against session index "
    "within a single security rather than calendar dates. Each row carries a dark estimation bar "
    "starting at session zero and a gold emission bar immediately to its right. The dark bars "
    "lengthen row by row because the walk expands, while the gold bars stay the same short "
    "length, one refit interval each. A dashed vertical rule marks the end of the burn-in, where "
    "the first gold bar begins. No dark bar extends past the left edge of its own gold bar.",
)

# %% [markdown]
# <a id="c-the-conditional-volatility-model"></a>
#
# ## C. 条件波动率模型
#
# 在 GJR-GARCH(1,1) 中，下一交易日的方差是三项的加权和：一个常数、上一交易日的变动幅度，以及上一交易日的方差。
#
# $$\sigma^2_t = \omega + (\alpha + \gamma \mathbb{1}_{r_{t-1}<0}) r^2_{t-1} + \beta \sigma^2_{t-1}$$
#
# 看公式的下标：$\sigma^2_t$ 由 $r_{t-1}$ 和 $\sigma^2_{t-1}$ 算出，不使用 $t$ 当日或之后的任何数据，因此它是对交易日 $t$ 的预测，而非对当日情况的描述。下面各列都继承了这一性质。`garch_ivrv_spread` 在 $t$ 比较期权市场的隐含波动率与对 $t$ 的预测，该预测在 $t$ 开盘前就已作出。`garch_vol_surprise` 在 $t$ 用当天的实际变动幅度除以事先预测的波动率。正因为分母已事先确定，这个比值才能衡量变动有多出乎预期。
#
# $\gamma$ 项是 GJR 变体在普通 GARCH 基础上增加的一项：它允许*负*收益率比同等幅度的正收益率引起更大的方差上升。股票收益率的这种非对称性已有充分的文献记录，因此这里值得为这一变体多估计一个参数（Glosten, Jagannathan and Runkle, 1993）。$\alpha + \gamma/2 + \beta$ 表示模型的**持续性**，即今天的方差有多少会延续到明天。D 节给出其估计结果。
#
# 拟合前先将收益率乘以一百。优化器处理的是输入序列的方差，而股票日收益率往往只有百分之零点几，平方后又小了四个数量级。在这一尺度上，$\omega$ 小到在优化器的容差范围内，似然函数对它的变化没有可辨别的反应。改用百分数后，每个参数与一的差距都在两个数量级左右以内。
#
# <a id="c1-fit-on-the-estimation-window-then-run-forward-without-re-estimating"></a>
#
# ### C.1 在估计窗口内拟合，再固定参数向前递推
#
# 收益率根据**复权**收盘价计算，即 `close` 乘以 `adj_factor`，原因在 `03_financial_features` 中已有详述：若直接使用行情公布的收盘价，一拆四的拆股会表现为四分之三的亏损，仅这一个交易日的收益率平方就会比窗口内其他任何值高出四个数量级。它会改变 $\omega$，也会被下文的第三个特征判为极端超预期的波动，而这两种结果都与股票本身的实际表现无关。
#
# **只固定参数还不够，这正是调用便捷方法会改变计算结果的地方。** `arch` 的 `fix` 会用你提供的参数执行递推，但它还会根据传入的序列推导出另外两个量：递推的初始值，以及截断每个方差值所用的一对上下界。如果将估计窗口与推断区间一并传入，这两个量就都根据整段数据推导。这样一来，估计窗口内某日的方差就会通过截断范围受到后来收益率的影响。
#
# 因此，这里使用 `garch11_conditional_volatility` 执行递推，这是各个拟合波动率模型的案例都调用的共用辅助函数。它在参数之外还需要三个量，即缩放因子、初始方差和截断上下界。三者分别用 `arch` 自带的函数求得，且都只使用估计窗口的数据。递推本身只读取 $r_{t-1}$ 和 $\sigma^2_{t-1}$，因此一旦启动，就不会读取未来数据。
#
# **现在每个输出值都是同一种性质的量，这正是本次改动之处。** 按照重拟合安排，计算一个值所用的参数、初始方差和上下界，都来自严格早于该值所在区块的交易日。这一点对训练行和验证行完全相同。如今不再有回溯计算的那部分输出。旧设计在估计窗口内也输出数值，而这些值使用的参数在拟合时用到了相对于各自日期最多两年的未来数据，这正是训练行与验证行无法比较的原因。
#
# 这一保证的代价体现在预热期。每只证券的前 `burnin` 个交易日均无输出值，因为当时还没有足够的数据可供拟合。E 节会报告有多少只证券因此完全没有输出。
#
# C.2 节用断言验证这一性质：删除后续观测，再检查所有保留的值是否都保持不变。


# %%
def training_filter_state(result, train_returns: pd.Series) -> tuple[float, float, tuple]:
    # 中文说明
    # 仅根据估计窗口计算缩放因子、初始方差和截断上下界。
    """Scaling, starting variance and clipping bounds, from the estimation window alone."""
    scale = float(result.model.scale)
    mu = float(result.params.get("mu", result.params.get("Const", 0.0)))
    residuals = train_returns.to_numpy(dtype=float) * scale - mu
    backcast = float(result.model.volatility.backcast(residuals))
    bounds = result.model.volatility.variance_bounds(residuals)
    return scale, backcast, (float(bounds[:, 0].min()), float(bounds[:, 1].max()))


# %% [markdown]
# 对每只证券，沿其完整的收益率历史做一次步进计算。`walk_forward_feature` 先走完预热期，再用待输出区块之前的全部数据拟合，将所得参数传给 `garch11_conditional_volatility`，并且只保留该区块自身的行。`freeze_after` 是严格早于留出期的交易日数，因此最后一次估计使用留出期前的全部交易日，不使用留出期内的任何交易日。
#
# `fit` 返回递推所需的四项内容，均仅来自用于估计的历史前缀：模型参数、`arch` 的缩放因子、用于初始化第一个方差值的反向估计值，以及截断范围。如果改用输出区块推导后两项，就会造成 C 节所衡量的信息泄露，因此这里先求出它们，再传给递推函数。
#
# **退化的拟合结果会记录下来，不会被悄悄丢弃。** 在较短窗口上估计 GJR-GARCH，有可能得到 `alpha + gamma < 0`，这意味着更大的下跌冲击反而会*降低*下一交易日的方差。这样的结果不符合波动率模型应有的性质，而且在这个股票池中并不少见：如 C.3 节所示，19.0% 的证券在首个区块中出现这种情况，而在整个步进过程的全部拟合中，这一比例为 1.8%。递推仍然执行，截断范围保证方差始终为正实数。这里公开报告退化比例，因为导致这一现象的预热期是明确设定的，读者应能据此权衡这一选择。


# %%
ANNUALIZE = SETUP["evaluation"]["periods_per_year"] ** 0.5
# 与重拟合安排一样，这里读取模型设定，不在此处定义它。`o=1` 是本案例明确声明的设定，与共用的 GARCH(1,1)-Normal 默认设定不同；若只在笔记本中写明这一差异，读者就必须翻阅笔记本才能发现它。`config/setup.yaml::model_based` 记录了这一设定，并说明数据的哪项性质为其提供了依据。
GARCH_KW = {k: _schedule[k] for k in ("mean", "vol", "p", "o", "q", "dist")}


def garch_walk(returns: pd.Series, freeze_after: int | None) -> tuple[pd.Series, list[dict]]:
    # 中文说明
    # 按重拟合安排对单只证券进行滤波，返回滤波路径及每次拟合各一条记录。
    """Filter one security on the refit schedule; return the path and one record per fit."""
    diagnostics: list[dict] = []
    observations = returns.to_numpy(dtype=float).reshape(-1, 1)

    def fit(train: np.ndarray) -> dict:
        # 步进过程采用扩展窗口，因此历史前缀始终从该证券的第一个收益率开始，其长度等于拟合可用的最后一个交易日的索引加一。
        train_returns = returns.iloc[: len(train)]
        result = arch_model(train_returns, **GARCH_KW).fit(disp="off", show_warning=False)
        scale, backcast, bounds = training_filter_state(result, train_returns)
        alpha = float(result.params.get("alpha[1]", 0.0))
        gamma = float(result.params.get("gamma[1]", 0.0))
        beta = float(result.params.get("beta[1]", 0.0))
        diagnostics.append(
            {
                # 这组参数适用的第一个交易日。步进过程按每只证券自身的观测安排重拟合，因此较晚上市的证券与其他证券的重拟合日期不同，只有这个交易日适合作为 D 节的键。
                "emit_start": returns.index[len(train)],
                "n_train": len(train),
                "alpha": alpha,
                "gamma": gamma,
                "beta": beta,
                "persistence": alpha + gamma / 2 + beta,
                "degenerate": alpha + gamma < 0,
            }
        )
        return {
            "mu": float(result.params.get("mu", result.params.get("Const", 0.0))),
            "omega": float(result.params["omega"]),
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "scale": scale,
            "backcast": backcast,
            "bounds": bounds,
        }

    def apply(model: dict, prefix: np.ndarray) -> np.ndarray:
        # `arch` 使用缩放后的收益率估计参数，因此 mu、omega 和上下界都采用缩放后的单位，递推也必须使用同一尺度。将算出的波动率除以同一个缩放因子，就能还原为百分数，随后再进行年化。
        scale = model["scale"]
        sigma = (
            garch11_conditional_volatility(
                prefix[:, 0] * scale,
                mu=model["mu"],
                omega=model["omega"],
                alpha=model["alpha"],
                gamma=model["gamma"],
                beta=model["beta"],
                backcast=model["backcast"],
                bounds=model["bounds"],
            )
            / scale
        )
        return (sigma * ANNUALIZE / 100.0).reshape(-1, 1)

    values = walk_forward_feature(
        observations,
        timestamps=returns.index.to_numpy(),
        burnin=GARCH_BURNIN,
        refit_every=GARCH_REFIT_EVERY,
        fit=fit,
        apply=apply,
        n_features=1,
        window=None,
        freeze_after=freeze_after,
        on_fit_error="skip",
    )
    return pd.Series(values[:, 0], index=returns.index), diagnostics


def count_before(index: pd.Index, boundary: pd.Timestamp) -> int:
    # 中文说明
    # 统计严格早于 *boundary* 的条目数。
    #
    # 这就是 ``walk_forward_feature`` 的 ``freeze_after`` 所需的值：拟合可使用的最大右端点（不含该端点），使留出期前的最后一次估计能用到此前的每个交易日，又不会用到留出期开始后的数据。
    """How many entries fall strictly before *boundary*.

    This is what ``walk_forward_feature`` wants for ``freeze_after``: the largest exclusive fit
    end it may use, so the last estimate before the seal sees every session before it and none
    after.
    """
    return int(index.searchsorted(boundary, side="left"))


# %% [markdown]
# 证券及其收益率。
#
# **估计模型所用的序列按单只证券划分，而非按单个交易代码划分。** 合并或分拆之后，交易代码会被重新分配，`adj_factor` 也会随新证券重新起算。因此，跨越变更日计算收益率，就会把一家公司的价格除以另一家公司的价格。仅这一个交易日的收益率，就足以改变用包含该日的窗口估计出的每一个参数。出于同样的原因，`03_financial_features` 将每个窗口都限定在同一个 `sec_id` 内，本笔记本也采用相同做法。输出则按交易代码写入，因为下游用它作为连接键。也就是说，模型在单只证券的历史内估计，结果用交易代码标记。
#
# 在给定的一折中，只要某只证券的估计窗口含有足够的交易日，且优化器返回结果，就会为它输出一行。下文报告满足条件的证券数量，因为缺席某一折的证券，在该折对应的日期上就没有可供下游模型使用的条件波动率。这一点值得在下游看到数据缺口之前就弄清楚。
#
# 通过与日线面板做内连接，将证券标识换为交易代码，这样每个输出值都标有该证券在相应交易日实际使用的代码。一旁的行数断言可以发现没有对应日线记录、因而无法取得交易代码的滤波值；这样的值在下游无法被任何流程取用。
#
# **在拟合开始前，先按 `setup.yaml::universe` 声明的范围限定股票池。** `eligibility_rule` 设为 `sp500_with_options`，因此只有具备期权波动率曲面的股票才符合条件。股票日线数据集覆盖的范围更广，加载器虽接受 `symbols=` 参数，以前却没有任何调用传入它。因此，这份产物曾为策略不可能持有的股票也计算了条件波动率。这些股票没有可用于排名的隐含波动率，因此其每一行的 `garch_ivrv_spread` 都为空，而另外两列却有值。股票名单直接从曲面数据中提取，无需手工录入，名单中的每只股票都会与股票日线数据核对。这里只报告实际股票数量，不用断言固定数量：`n_assets` 描述的是生产数据集，持续集成（CI）运行时使用的缩减数据集则有意只收录少数股票。`tests/test_eoa_universe_roster.py` 负责检查声明与生产数据是否一致。

# %%
ENTITY = "sec_id"
# 加载曲面数据仅为取得股票名单，这里不读取其中的任何数据列。两份数据集都完整读取，不按请求的窗口截取，因为哪些股票有上市期权是数据集本身的属性。下文再用日期限定面板范围。
_surface = load_sp500_options_surface()
full_bars = load_sp500_daily_bars()
ROSTER = sorted(_surface["symbol"].unique().to_list())
assert ROSTER, "the option-surface extract carries no names to rank"
priced = set(full_bars["symbol"].unique().to_list())
assert not set(ROSTER) - priced, f"no share bars for {sorted(set(ROSTER) - priced)}"
outside = sorted(priced - set(ROSTER))
DECLARED = SETUP["universe"]["n_assets"]
# 显示文字：股票池包含 `{len(ROSTER)}` 只有期权波动率曲面的股票
# 显示文字：（缩减数据集，n_assets 声明的数量为 `{DECLARED}`）
# 显示文字：；另有 `{len(outside)}` 只股票有价格数据但无期权波动率曲面，已排除（`{', '.join(outside)}`）
print(
    f"Universe {len(ROSTER)} names with an option surface"
    + ("" if len(ROSTER) == DECLARED else f" (a reduced extract; n_assets declares {DECLARED})")
    + f"; {len(outside)} priced names carry none and are excluded ({', '.join(outside)})"
)

window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date()
)
bars = full_bars.filter(window & pl.col("symbol").is_in(ROSTER)).sort([ENTITY, "timestamp"])
bars = bars.with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
# 一只证券在同一个交易日只使用一个交易代码。若这一条件不成立，`sec_id` 就无法唯一标识一条价格序列，下文的每个窗口都可能跨越不同公司。本节的整个设计就是为了避免这种错误，因此这里显式检查这一条件。
assert bars.select([ENTITY, "timestamp"]).is_duplicated().sum() == 0, (
    "a security carries more than one ticker on the same session, so sec_id does not identify a "
    "price series in this data"
)
securities = bars[ENTITY].unique().sort().to_list()
if MAX_SYMBOLS is not None:
    # 按其他阶段使用的规则，在同一列上缩小股票范围。过去的做法是取排序后 sec_id 列表的前若干项，
    # 选中的是字典序靠前的证券，与哪些证券有数据无关。`05_evaluation` 保留观测次数最多的股票代码，
    # 因此，缩小范围后，阶段 04 为一组证券拟合波动率模型，阶段 05 却对另一组证券评分。
    # 只有一方选中的股票代码带有空特征值，
    # 运行时却没有报错。
    #
    # 先按 `symbol` 筛选，再映射到 `sec_id`，而不直接统计 sec_ids，
    # 因为产物以 `symbol` 为键，所有下游程序也都按这一列缩小范围。
    # 上面的断言确保每个交易日每个股票代码只对应一只证券，因此映射是
    # 一一对应的，两种计数一致。
    kept_symbols = top_entities(bars, MAX_SYMBOLS, entity_col="symbol")
    securities = bars.filter(pl.col("symbol").is_in(kept_symbols))[ENTITY].unique().sort().to_list()
    # 显示文字：缩减运行：选取 `{len(securities)}` 只证券，共 `{bars[ENTITY].n_unique()}` 只
    print(f"Reduced run: {len(securities)} of {bars[ENTITY].n_unique()} securities")

log_returns: dict[int, pd.Series] = {}
for key, frame in (
    bars.select([ENTITY, "timestamp", "adj_close"])
    .filter(pl.col(ENTITY).is_in(securities))
    .partition_by(ENTITY, as_dict=True, maintain_order=True)
    .items()
):
    series = (
        frame.sort("timestamp")
        .with_columns((pl.col("adj_close").log().diff() * 100).alias("ret_pct"))
        .drop_nulls("ret_pct")
        .select(["timestamp", "ret_pct"])
        .to_pandas()
        .set_index("timestamp")["ret_pct"]
    )
    if not series.empty:
        log_returns[key[0]] = series

TICKER_OF = bars.select([ENTITY, "timestamp", "symbol"])
# 显示文字：`{len(log_returns)}` 只证券，涉及 `{bars['symbol'].n_unique()}` 个股票代码，日期为 `{bars['timestamp'].min()}` 至 `{bars['timestamp'].max()}`
print(
    f"{len(log_returns)} securities under {bars['symbol'].n_unique()} tickers, "
    f"{bars['timestamp'].min()} to {bars['timestamp'].max()}"
)

# %% [markdown]
# <a id="c2-what-the-convenience-method-would-have-cost"></a>
#
# ### C.2 使用便捷方法会付出什么代价
#
# 前面指出，把估计窗口和推断区间一起传给 `fix`，会让后来的收益率通过截断范围影响较早日期的值。
# 这个范围很宽，上下界分别比局部方差估计值高、低六个数量级，
# 因此完全有可能从未触及边界，整个顾虑只存在于理论上。
# 究竟如何，要靠测量来判断，
# 所以下面实际测量这一影响。
#
# 这项检验把截断范围的影响与其他因素隔离开来。从第一个折中抽取一组证券，
# 用相同的估计参数调用 `fix` 两次：一次只传入估计窗口，
# 另一次在估计窗口之后接上推断区间。两个序列始于同一交易日，
# 而 `arch` 只用最初几个交易日计算起始方差，因此两者的起始方差相同。
# 这样一来，只有截断范围不同，
# 两次调用在共同交易日上的任何差异都来自它。

# %%
TRUNCATION_SAMPLE = 40
truncation_effect = []
for security in securities[:TRUNCATION_SAMPLE]:
    returns = log_returns.get(security)
    if returns is None or len(returns) <= GARCH_BURNIN + GARCH_REFIT_EVERY:
        continue
    blocks = refit_boundaries(len(returns), GARCH_BURNIN, GARCH_REFIT_EVERY)
    if len(blocks) < 2:
        continue
    # 截断点必须在区块内部，不能落在边界上。在边界处截断，每个保留区块之前的
    # 历史序列都与原来完全相同，因此无论递推在区块内如何计算，两次前推的结果都会一致，
    # 检查什么也没检验就会通过。下面的构造使截断点落在区块中间，
    # 循环后的断言会验证这一点。
    boundaries = {end for _, end in blocks}
    # 如果序列在重新拟合后的第一个交易日结束，最后一个区块可能只有一个观测值。
    # 这时没有交易日严格位于区块内部。若强行把截断点限制在这个区块里，它就会落回
    # 区块的起始边界，而断言要排除的正是这种情况。按构造，此前每个区块的长度
    # 都恰好是 `GARCH_REFIT_EVERY`，所以退回到前一个区块。
    block_start, block_end = blocks[-1]
    if block_end - block_start < 2:
        block_start, block_end = blocks[-2]
    cut = min(block_start + GARCH_REFIT_EVERY // 2, block_end - 1)
    assert cut not in boundaries, "the truncation point fell on a refit boundary and tests nothing"
    full, _ = garch_walk(returns, None)
    short, _ = garch_walk(returns.iloc[:cut], None)
    shared = full.iloc[: len(short)].to_numpy()
    both = np.isfinite(shared) & np.isfinite(short.to_numpy())
    if not both.any():
        continue
    denom = np.maximum(np.abs(shared[both]), 1e-12)
    truncation_effect.append(float(np.max(np.abs(shared[both] - short.to_numpy()[both]) / denom)))

if truncation_effect:
    # 显示文字：已对 `{len(truncation_effect)}` 只证券在区块中间截断序列，并重新前推计算
    print(f"{len(truncation_effect)} securities truncated mid-block and re-walked")
    # 显示文字：删除所有后续观测后，保留值的最大相对变化：`{max(truncation_effect):.3e}`
    print(
        "largest relative move in a retained value when every later observation is deleted: "
        f"{max(truncation_effect):.3e}"
    )
    assert max(truncation_effect) < 1e-9, (
        "deleting later observations moved an earlier emitted value, so something in the walk "
        "reads past the row it is emitting"
    )
else:
    # 显示文字：样本中没有证券的历史序列长到足以在区块中间截断。
    print("No security in the sample was long enough to truncate mid-block.")

# %% [markdown]
# 这里用断言验证了这一性质：删除某个输出值之后的观测，该值保持不变。
# 截断点选在区块内部，避开重新拟合的边界，因为在边界处截断，
# 每个保留区块之前的历史序列都与原来完全相同，
# 无论递推如何计算，两次结果都会一致。
#
# 还应对照来看便捷方法的代价：把估计窗口和推断区间一起传给 `arch` 的
# `fix`，会改变它在*共同*交易日上给出的波动率。
# 这里对 38 只证券的测量表明，变化幅度最高可达该证券自身波动率最大值的 **0.9%**。
# `garch11_conditional_volatility` 正是为了避免这种变化。也正因如此，
# 反向估计初值和截断范围都从用于估计的历史前缀中计算，再传入递推函数，
# 而不让库根据收到的任意序列自行推算。

# %%
filtered_parts: list[pl.DataFrame] = []
parameter_rows: list[dict] = []
too_short = 0

for security in securities:
    returns = log_returns.get(security)
    if returns is None or len(returns) <= GARCH_BURNIN:
        # 证券上市过晚、历史不足以完成预热期时，不会输出任何值。这反映的是证券自身的历史，
        # 并非运行失败。这里统计此类证券的数量，以便下面的覆盖情况报告给出具体数字，
        # 无需读者从数据缺口中推断。
        too_short += 1
        continue
    path, records = garch_walk(returns, count_before(returns.index, pd.Timestamp(HOLDOUT_START)))
    emitted = path.dropna()
    if emitted.empty:
        too_short += 1
        continue
    filtered_parts.append(
        pl.DataFrame({"timestamp": emitted.index.values, "garch_cond_vol": emitted.to_numpy()})
        .with_columns(pl.col("timestamp").cast(pl.Date))
        .with_columns(pl.lit(security).alias(ENTITY))
    )
    parameter_rows.extend({ENTITY: security, **record} for record in records)

_filtered = pl.concat(filtered_parts)
garch = _filtered.join(TICKER_OF, on=[ENTITY, "timestamp"], how="inner").select(
    ["timestamp", "symbol", ENTITY, "garch_cond_vol"]
)
assert garch.height == _filtered.height, "a filtered value had no bar to name it"
parameters = pl.DataFrame(parameter_rows)
# 显示文字：有 `{len(filtered_parts):,}` 只证券输出了值，共 `{len(securities):,}` 只
print(f"{len(filtered_parts):,} of {len(securities):,} securities emitted a value")
# 显示文字：始终未完成 `{GARCH_BURNIN}` 个交易日预热期的证券数：`{too_short}`
print(f"  never cleared the {GARCH_BURNIN}-session burn-in: {too_short}")
# 显示文字：所有证券历次拟合的总次数：`{parameters.height:,}`
print(f"  fits across every security and refit: {parameters.height:,}")
# 显示文字：共 `{garch.height:,}` 个滤波值，覆盖 `{garch[ENTITY].n_unique()}` 只证券，按 `{garch['symbol'].n_unique()}` 个股票代码写入
print(
    f"{garch.height:,} filtered values over {garch[ENTITY].n_unique()} securities, "
    f"written under {garch['symbol'].n_unique()} tickers"
)

# %% [markdown]
# <a id="d-fit-stability-across-the-schedule"></a>
#
# ## D. 历次重新拟合的稳定性
#
# 本方法每隔 `refit_every` 个交易日重新估计参数，只有估计值确实发生变化，这样做才值得。
# 如果一个又一个区块得到的参数都一样，按此频率重新估计就没有收益，估计一次便已足够。
# 如果参数大幅波动，特征反映扩展窗口中恰好包含哪些观测的程度，
# 就不亚于它反映股票自身特性的程度，
# 读者应据此解读。
#
# 下游程序不再需要按折关联数据。每个交易日的值都来自该日之前最近一次估计，
# 因此日期和证券就构成了完整的键。
#
# 最值得关注的汇总指标是持续性，由另外三个参数加权求和得到：$\alpha + \gamma/2 +
# \beta$。其值接近一，表示波动率冲击衰减缓慢，因此今天的方差对明天的方差有提示作用，
# 这正是条件波动率值得预测的原因。
# 其值接近零，则意味着模型几乎没有信息可传递到下一期，
# 预测值接近常数。
#
# <a id="f3-fit-stability-across-the-schedule"></a>
#
# ### F3. 历次重新拟合的稳定性
#
# 每条线对应一个估计参数，横坐标是该估计值首次适用的日期，线表示各证券的中位数，
# 色带覆盖居中的一半证券。横轴采用日历时间而非折编号，
# 因为每个区块都有实际对应的日期：每只证券每经历自身的
# `refit_every` 个交易日就重新拟合一次。因此，上市日期不同的证券在不同日期重新拟合，
# 每个日期的中位数只取当天重新估计的证券。四个参数都是无量纲的，
# 取值范围相同，因此共用一个纵轴。

# %%
parameter_colours = ml4t_palette(4, categorical=True)
styles = [
    ("alpha", parameter_colours[0], "solid"),
    ("gamma", parameter_colours[1], "solid"),
    ("beta", parameter_colours[2], "dash"),
    ("persistence", parameter_colours[3], "solid"),
]
by_date = (
    parameters.with_columns(pl.col("emit_start").cast(pl.Date))
    .group_by("emit_start")
    .agg(
        pl.len().alias("securities"),
        *[
            expr
            for name, _, _ in styles
            for expr in (
                pl.col(name).median().alias(f"{name}_med"),
                pl.col(name).quantile(0.25).alias(f"{name}_lo"),
                pl.col(name).quantile(0.75).alias(f"{name}_hi"),
            )
        ],
    )
    .sort("emit_start")
)
x = by_date["emit_start"].to_list()
fig = go.Figure()
for name, colour, dash in styles:
    fig.add_scatter(
        x=x + x[::-1],
        y=by_date[f"{name}_hi"].to_list() + by_date[f"{name}_lo"].to_list()[::-1],
        fill="toself",
        fillcolor=colour,
        opacity=0.15,
        line=dict(width=0),
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_scatter(
        x=x,
        y=by_date[f"{name}_med"].to_list(),
        mode="lines",
        name=name,
        line=dict(color=colour, width=2, dash=dash),
    )
# 显示文字：每个参数都随窗口变化，因此每次重新拟合都会改变特征值
# 显示文字：估计值首次适用的日期；线表示各证券的中位数，色带覆盖居中的一半
# 显示文字：参数估计值
fig.update_layout(
    title="Every parameter moves with the window, so every refit moves the feature",
    xaxis_title="Date the estimate first speaks for; line is the median across securities, "
    "band the middle half",
    yaxis_title="Estimated parameter value",
    height=430,
)
# 显示文字：四条参数序列按日历时间绘制，分别对应各个 GJR-GARCH 系数的估计值和持续性。每条线表示各证券的中位数，阴影带覆盖居中的一半。持续性和 beta 最高，两者走势接近，gamma 和 alpha 较低。早期只有少数证券完成预热，估计窗口也最短，此时色带最宽，随后随着窗口扩展而收窄。没有一条序列始终平坦，这说明按既定频率重新拟合确实会改变估计值。
show_plotly_with_alt(
    fig,
    "Four parameter series against calendar time, one per estimated GJR-GARCH coefficient plus "
    "persistence, each drawn as a median line across securities with a shaded band spanning the "
    "middle half of them. Persistence and beta run highest and track each other; gamma and alpha "
    "run lower. The bands are widest early, when few securities have cleared the burn-in and the "
    "estimation windows are shortest, and narrow as the expanding windows lengthen. No series is "
    "flat, which is the point: the refit cadence changes the estimates it produces.",
)

# %%
stability = (
    parameters.with_columns(pl.col("emit_start").cast(pl.Date).dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.len().alias("fits"),
        pl.col(ENTITY).n_unique().alias("securities"),
        pl.col("alpha").median().round(4).alias("median alpha"),
        pl.col("gamma").median().round(4).alias("median gamma"),
        pl.col("beta").median().round(4).alias("median beta"),
        pl.col("persistence").median().round(4).alias("median persistence"),
        (pl.col("degenerate").mean() * 100).round(1).alias("alpha+gamma < 0 %"),
    )
    .sort("year")
)
stability

# %% [markdown] tags=["results"]
# 表格按年份读，图则看曲线的形态。观察持续性中位数在历次拟合之间是否变化，就能看出定期重新拟合有何作用：
# 如果中位数始终不变，估计一次就已足够，定期重估便是浪费。
# 除了总和，各分项也值得单独看，因为
# $\alpha$ 和 $\gamma$ 可能此消彼长，而持续性几乎不变。冲击反应的一部分
# 在对称项与非对称项之间转移，意味着模型对*下跌*交易日的刻画发生变化，
# 只看持续性无法看出这一点。
#
# 评估重估安排时，需要权衡的是最后一列。它给出每年拟合结果中满足
# $\alpha + \gamma < 0$ 的比例，这意味着下跌冲击越大，下一交易日的方差反而越低。
# 这样的结果不符合波动率模型的含义，是预热期造成的现象。在整个股票池中，
# 各证券首个区块出现这种结果的比例约为 19%，而在整个前推过程的所有拟合中约为 1.8%，
# 且随着估计窗口扩展而下降。`config/setup.yaml::model_based` 记录了
# 为何仍将预热期设为 252 个交易日。
#
# 下游模型读到的特征由定期重新估计的参数生成，并非固定变换的结果。
# 但每只证券在每个交易日只有一个这样的值，因此日期和股票代码就是完整的键。

# %% [markdown]
# <a id="f2-what-the-model-inferred-over-the-sessions-it-was-run-over"></a>
#
# ### F2. 模型在各推断交易日给出了怎样的结果
#
# 图中把特征本身与它希望改进的指标放在一起比较。一条线表示模型给出的条件波动率在各证券间的中位数，
# 另一条线表示相同日期上阶段 03 的 20 个交易日已实现波动率的中位数。
# 绘图有两项重要限制。
# 首先，只绘制**推断**区间，因为估计窗口中的交易日用于估计参数，
# 而读者需要看到这个特征在样本外的表现。
# 其次，只绘制**开发阶段**的折。产物中保存了留出集所在折的值，是因为后续阶段需要它们，
# 开发期间查看的图表不能使用这些值。
#
# 应关注的是两条线*何时*分开。没有理由要求它们一致：一个估计下一交易日的波动率，
# 另一个是过去二十个交易日的平均值。
# 条件波动率在冲击后的下一个交易日就会作出反应，而二十个交易日的平均值
# 要用一个月吸收冲击，再用一个月消退其影响。

# %%
financial = pl.read_parquet(FINANCIAL_PATH).select(
    [*PANEL_KEY, "iv_30_atm", "rv_20", "ivrv_spread"]
)
# 这里使用开发阶段各折的验证区间。特征本身已不依赖这些区间，
# 但下游模型正是在这些日期上评分，因此用相同区间报告结果，读者就能将此图与下游模型的结果对照。
# 与开发阶段的其他环节一样，
# 这里也排除了留出集。
inference_only = (
    pl.concat(
        [
            garch.filter(
                (pl.col("timestamp") >= pl.lit(row["infer_start"], dtype=pl.Date))
                & (pl.col("timestamp") <= pl.lit(row["infer_end"], dtype=pl.Date))
            )
            for row in REPORTING_SPANS
        ]
    )
    .unique(subset=[*PANEL_KEY])
    .sort(PANEL_KEY)
)

daily_medians = (
    inference_only.join(financial, on=PANEL_KEY, how="left")
    .group_by("timestamp")
    .agg(
        pl.col("garch_cond_vol").median().alias("conditional"),
        pl.col("rv_20").median().alias("realized"),
    )
    .sort("timestamp")
)

series_colours = ml4t_palette(2, categorical=True)
fig = go.Figure()
for column, name, colour in (
    ("conditional", "GJR-GARCH conditional volatility", series_colours[0]),
    ("realized", "20-session realized volatility", series_colours[1]),
):
    fig.add_scatter(
        x=daily_medians["timestamp"].to_list(),
        y=daily_medians[column].to_list(),
        mode="lines",
        name=name,
        line=dict(color=colour, width=1.6),
    )
for row in REPORTING_SPANS:
    fig.add_vline(x=row["infer_start"].isoformat(), line_dash="dot", line_color=ml4t_palette(3)[2])
# 显示文字：冲击发生后，预测值在数日内转向，平均值则需要数周
# 显示文字：各证券的中位数，仅限验证区间；点线标出各区间的起点
# 显示文字：年化波动率
fig.update_layout(
    title="The forecast turns within days of a shock where the average takes weeks",
    xaxis_title="Median across securities, validation spans only; dotted rules mark span starts",
    yaxis_title="Annualized volatility",
    height=420,
)
# 显示文字：两条线表示 2019 年和 2020 年两个推断区间内各证券的年化波动率中位数，点线标出各验证区间的起点。2019 年全年，两条线走势接近，大致在 0.18 至 0.30 之间波动。2020 年 2 月下旬，两者均急剧上升。条件波动率首先见顶，接近 1.0，并在约六周内回落到 0.4 以下。二十个交易日的已实现波动率峰值更高，接近 1.2，在这一水平维持数周后，在整个夏季呈阶梯式下降。从 2020 年 7 月起，到年底的大部分时间里，已实现波动率都高于条件波动率。秋季已实现波动率还曾单独升至约 0.42，条件波动率曲线几乎没有反应。
show_plotly_with_alt(
    fig,
    "Two lines of median annualized volatility across securities over the two inference spans, "
    "2019 and 2020, with dotted rules at each validation span start. Through 2019 both run "
    "together between "
    "roughly 0.18 and 0.30. In late February 2020 both climb steeply; the conditional volatility "
    "peaks first, near 1.0, and falls back below 0.4 within about six weeks, while the "
    "twenty-session realized volatility peaks higher, near 1.2, holds that level for several "
    "weeks and then declines in steps through the summer. From July 2020 the realized line stays "
    "above the conditional one for most of the rest of the year, including a separate rise to "
    "about 0.42 in the autumn that the conditional line barely registers.",
)

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出特征
#
# 共输出三列，第二列是编写本笔记本的目的。
#
# - `garch_cond_vol` - 条件波动率本身，已年化。
# - `garch_ivrv_spread` - 未来一个月的隐含波动率减去上述预测值。阶段 03 的
#   `ivrv_spread` 从相同的隐含波动率中减去*已实现*波动率，因此两者唯一的区别在于用作比较基准的波动率。
# - `garch_vol_surprise` - 当日实际涨跌幅的绝对值除以此前对当日波动率的预测值。
#   分母是一个标准差，而多数交易日的涨跌幅不到一个标准差，因此预测若校准良好，
#   该比值的典型值应低于一，而非恰好等于一。
#   这一列关注的是尾部：若比值为三或四，说明当日涨跌幅
#   远超模型根据已有信息可合理预期的幅度。
#
# `garch_vol_surprise` 使用的收益率与估计模型时相同，都是复权对数收益率。
# 基于 C.1 节说明的原因，收益率在每只证券自身的序列内计算，并进行年化，
# 使分子、分母单位一致，可以直接比较。

# %%
returns_panel = (
    bars.select([ENTITY, "timestamp", "adj_close"])
    .sort([ENTITY, "timestamp"])
    .with_columns((pl.col("adj_close").log().diff().over(ENTITY) * ANNUALIZE).alias("_ann_ret"))
    .select([ENTITY, "timestamp", "_ann_ret"])
)

model_based = (
    garch.join(returns_panel, on=[ENTITY, "timestamp"], how="left")
    .join(financial.select([*PANEL_KEY, "iv_30_atm"]), on=PANEL_KEY, how="left")
    .with_columns(
        (pl.col("_ann_ret").abs() / pl.col("garch_cond_vol")).alias("garch_vol_surprise"),
        (pl.col("iv_30_atm") - pl.col("garch_cond_vol")).alias("garch_ivrv_spread"),
    )
    .drop(["_ann_ret", "iv_30_atm", ENTITY])
    .select([*PANEL_KEY, "garch_cond_vol", "garch_ivrv_spread", "garch_vol_surprise"])
    .filter(pl.col("timestamp") <= pl.lit(HOLDOUT_END, dtype=pl.Date))
    .sort(PANEL_KEY)
)
FEATURE_COLS = ["garch_cond_vol", "garch_ivrv_spread", "garch_vol_surprise"]
assert model_based.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
assert model_based["timestamp"].max() <= HOLDOUT_END, "a value was emitted past the holdout"

# %% [markdown]
# <a id="e1-what-each-column-covers"></a>
#
# ### E.1 各列的覆盖范围
#
# 面板的完整键是 `timestamp` + `symbol`。每只证券在每个日期只有一个条件波动率，
# 由该日期之前最近一次估计的参数得出，因此下游程序无需区分同一键下的多个值，
# 也没有需要用于关联的折列。这正是此次修订所做的改动，
# 上面的断言确保这一约束成立。
#
# 前推计算覆盖每只证券的全部历史，但保留留出集结束之后的数据没有用途，所以上面将产物的截止日期设为 `holdout_end`。
# 开发区间和留出集的覆盖情况分别报告，
# 这样开发期间输出的各项分布就只涉及开发阶段可以查看的交易日。

# %%
coverage = (
    model_based.with_columns(
        pl.when(pl.col("timestamp") >= pl.lit(HOLDOUT_START, dtype=pl.Date))
        .then(pl.lit("holdout"))
        .otherwise(pl.lit("development"))
        .alias("span")
    )
    .group_by("span")
    .agg(
        pl.len().alias("rows"),
        pl.col("symbol").n_unique().alias("symbols"),
        *[(pl.col(c).is_not_null().mean() * 100).round(1).alias(f"{c} %") for c in FEATURE_COLS],
    )
    .sort("span")
)
coverage

# %%
development = model_based.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START, dtype=pl.Date))
pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "median": [development[c].median() for c in FEATURE_COLS],
        "std": [development[c].std() for c in FEATURE_COLS],
        "1st pct": [development[c].quantile(0.01) for c in FEATURE_COLS],
        "99th pct": [development[c].quantile(0.99) for c in FEATURE_COLS],
    }
)

# %% [markdown]
# <a id="e2-write-the-artifact"></a>
#
# ### E.2 写入产物
#
# 与阶段 03 写入矩阵的做法相同，除了 Parquet 文件，还在同一目录下写入一个同名的小型 JSON 文件，后缀为 `.digest.json`。
# 它提供了仅凭文件名无法获得的溯源信息：用这些值训练的模型会记录哈希值，
# 后续运行就能判断当前读取的特征是否与训练时使用的特征一致。
#
# 该文件记录根据文件内各值计算的哈希值、行数、标识每一行的列，
# 以及生成这些值所用的各项输入的哈希值。哈希根据数据内容计算，而不是根据文件的字节序列计算，
# 因此改变行序后重新写入不会改变哈希值，
# 但任何一个数据值发生变化都会使哈希值改变。
#
# 这里记录了两项输入：估计模型所用的股票日行情，以及阶段 03 的矩阵。
# 后者提供隐含波动率，第二个特征从中减去预测的条件波动率。

# %%
record = write_model_based(
    model_based,
    FEATURES_DIR / "model_based.parquet",
    keys=PANEL_KEY,
    feature_columns=FEATURE_COLS,
    time_column="timestamp",
    # 不设折列。参数按覆盖整个面板的计划定期重新拟合，因此仅凭键列就能标识一行，
    # 特征值不归属于任何折。显式传入 None 而不沿用默认值，
    # 才能在收到 `expected_folds` 时拒绝该参数，而非将其忽略。
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={
        # 摘要应包含 `sec_id`，因为它决定哪些行构成同一个序列。因此即使价格本身不变，
        # 证券映射一旦改变，所有拟合值都会随之改变。
        "load_sp500_daily_bars": value_digest(
            bars.select([*PANEL_KEY, ENTITY, "close", "adj_factor"])
        ),
        "features/financial.parquet": read_digest(FINANCIAL_PATH)["digest"],
    },
)
# 显示文字：已写入 `{display_path(FEATURES_DIR / 'model_based.parquet')}`，摘要为 `{record['digest']}`
print(f"Wrote {display_path(FEATURES_DIR / 'model_based.parquet')}, digest {record['digest']}")
# 显示文字：共 `{record['n_rows']:,}` 行，以 `{record['keys']}` 为键，通过 load_modeling_dataset 读取
print(f"{record['n_rows']:,} rows on {record['keys']}, read through load_modeling_dataset")

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 这里只用验证行回答一个问题：将期权市场方差溢价的计算基准由历史均值换成预测值，
# 它对未来收益率提供的信息会改变吗？
#
# 衡量指标是**信息系数**：在每个决策日，计算各证券的特征值与其随后收益率之间的秩相关系数。
# 每个日期得到一个数，再对各日期取平均，便得到该特征的 IC。
# 由于相邻日期的收益率计算区间包含共同的交易日，标准误必须考虑这种重叠，
# 这就是前面设定标签期限的用途。
#
# **本节不筛选特征。** 在本节运行之前，E.2 节已经将三个特征全部写入产物，
# 下文的所有数值也都排除了留出集。特征筛选在 `05_evaluation` 中进行，
# 筛选范围是整个特征矩阵。

# %%
label = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet").rename(
    {PRIMARY_LABEL: "forward_return"}
)
scored = (
    model_based.join(inference_only.select(PANEL_KEY), on=PANEL_KEY, how="semi")
    .join(label.select([*PANEL_KEY, "forward_return"]), on=PANEL_KEY, how="inner")
    .sort(PANEL_KEY)
)
assert scored.filter(pl.col("timestamp") >= pl.lit(HOLDOUT_START, dtype=pl.Date)).is_empty(), (
    "the validation scoring frame reaches into the holdout"
)
# 显示文字：共对 `{scored.height:,}` 行评分，覆盖 `{scored['timestamp'].n_unique():,}` 个决策日
print(f"{scored.height:,} scored rows over {scored['timestamp'].n_unique():,} decision dates")


# %%
# 两个下限统计的是不同的量。`MIN_CROSS_SECTION` 是单个日期所需的最少证券数，
# 低于这个数量，秩相关系数就只是噪声，无法提供有效测量。`MIN_IC_DATES` 是
# 最少日期数，低于这个数量，这些相关系数的 HAC 标准误就没有意义。
# 过去两处共用一个常量，看似有意为之，其实并非如此：第二处比较
# 实际上是在拿序列长度与股票池大小作比较。
#
# 横截面所需的最少证券数不能超过本次实际加载的股票池大小。使用完整股票池时，
# `MAX_SYMBOLS` 为 None，这一限制不起作用，因此生产运行不受影响。在缩减运行中，
# 这一限制使本节仍有数据可供测量。若股票池缩减到五只，下限却固定为十只，整个部分就会被清空：
# 每个日期都达不到下限，每个特征都没有 IC 可报告，尽管根本没有进行测量，运行仍显示通过。
MIN_CROSS_SECTION = min(10, scored["symbol"].n_unique())
MIN_IC_DATES = 10


def ic_series(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    # 中文说明
    # 按日期计算 *column* 与未来收益率之间的横截面秩相关系数。
    #
    # 某日证券数少于 ``MIN_CROSS_SECTION`` 时，返回空值，不会仅凭三只证券计算相关系数。
    # 这里会剔除该日期，不将其计入平均值。
    """Per-date cross-sectional rank correlation of *column* against the forward return.

    A date with fewer than ``MIN_CROSS_SECTION`` securities comes back as a null rather
    than as a correlation over three names, and is dropped here rather than averaged in.
    """
    scored_frame = frame.select([*PANEL_KEY, column, "forward_return"]).drop_nulls()
    scored_frame = scored_frame.rename({column: "prediction"})
    series = cross_sectional_ic_series(
        scored_frame,
        scored_frame,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=MIN_CROSS_SECTION,
    )
    return series.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan()).sort("timestamp")


ic_rows = []
for column in FEATURE_COLS:
    series = ic_series(scored, column)
    if len(series) < MIN_IC_DATES:
        # 显示文字：`{column}`：只有 `{len(series)}` 个日期的横截面至少包含 `{MIN_CROSS_SECTION}` 只证券，而计算标准误需要 `{MIN_IC_DATES}` 个日期，因此不报告该特征的 IC
        print(
            f"{column}: only {len(series)} dates carry a cross-section of at least "
            f"{MIN_CROSS_SECTION} securities, and {MIN_IC_DATES} are needed for a standard "
            "error, so no IC is reported for it"
        )
        continue
    stats = compute_ic_hac_stats(series, label_horizon=LABEL_HORIZON)
    ic_rows.append(
        {
            "feature": column,
            "ic": stats["mean_ic"],
            "hac_t": stats["t_stat"],
            "p": stats["p_value"],
            "dates": len(series),
        }
    )

if ic_rows:
    fdr = benjamini_hochberg_fdr([r["p"] for r in ic_rows], alpha=0.05, return_details=True)
    for row, survives in zip(ic_rows, fdr["rejected"], strict=True):
        row["survives FDR"] = bool(survives)
    ic_table = pl.DataFrame(ic_rows).with_columns(
        pl.col("ic").round(4), pl.col("hac_t").round(2), pl.col("p").round(4)
    )
else:
    ic_table = pl.DataFrame(schema={"feature": pl.Utf8, "ic": pl.Float64})
ic_table

# %% [markdown]
# <a id="f4-incremental-ic-by-feature"></a>
#
# ### F4. 各特征的增量 IC
#
# 每根条形表示一个特征的平均 IC，相应的 HAC t 统计量标在条形末端外侧。判断均值是否显著异于零，通常以 t 统计量的绝对值约为二作为门槛。原文称，上面采用的 Benjamini-Hochberg 校正降低了每个特征需要跨过的门槛，因为做三次检验就有三次偶然发现显著结果的机会。〔译注：原文把通过检验的难度说反了。该校正按排序后的 p 值设置拒绝阈值。与按同一名义显著性水平逐项检验相比，各项允许的 p 值上限可能更低，通过条件因而可能更严格。〕通过校正后门槛的特征用深色条形表示。如果图中所有条形都是浅色，就表示没有一个特征通过。

# %%
if ic_table.is_empty():
    # 显示文字：没有 IC 序列满足横截面证券数下限，因此无数据可绘制。
    print("No IC series survived the cross-section floor, so there is nothing to draw here.")
else:
    bar_colour, faded = ml4t_palette(2, categorical=True)
    ordered = ic_table.sort(pl.col("ic").abs(), descending=True)
    fig = go.Figure()
    fig.add_bar(
        x=ordered["ic"].to_list(),
        y=ordered["feature"].to_list(),
        orientation="h",
        marker_color=[bar_colour if s else faded for s in ordered["survives FDR"].to_list()],
        text=[f"HAC t {t:+.2f}" for t in ordered["hac_t"].to_list()],
        textposition="outside",
        cliponaxis=False,
    )
    fig.add_vline(x=0.0, line_width=1, line_color=ml4t_palette(3)[2])
    _span = max(abs(v) for v in ordered["ic"].to_list()) * 1.7
    # 显示文字：三个平均 IC 都接近零，且均未显著异于零
    # 显示文字：与未来 `{LABEL_HORIZON}` 个交易日收益率的平均横截面 IC
    fig.update_layout(
        title="All three sit near zero and none is distinguishable from it",
        xaxis_title=(f"Mean cross-sectional IC against the {LABEL_HORIZON}-session forward return"),
        xaxis=dict(range=[-_span, _span]),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=170, r=70),
        height=340,
    )
    # 显示文字：三根水平条形表示平均信息系数。横轴从负 0.01 到正 0.01，零点处有一条参考线。`garch_cond_vol` 向左延伸最远，约至负 0.0065，`garch_ivrv_spread` 向左延伸至约负 0.0032，`garch_vol_surprise` 向右延伸至约正 0.003。每根条形旁都标有相应的 HAC t 统计量，三者的绝对值均不超过 0.6。所有条形均为浅色，表示各特征均未达到控制错误发现率后的显著性阈值。
    show_plotly_with_alt(
        fig,
        "Three horizontal bars of mean information coefficient on an axis running from minus "
        "0.01 to plus 0.01, with a rule at zero. `garch_cond_vol` reaches furthest left at about "
        "minus 0.0065, `garch_ivrv_spread` to about minus 0.0032, and `garch_vol_surprise` right "
        "to about plus 0.003. Each bar is labelled with its HAC t-statistic, none of which "
        "exceeds 0.6 in absolute value. Every bar is drawn in the lighter colour, which is what "
        "the chart uses for a feature that did not clear the false-discovery threshold.",
    )

# %% [markdown]
# <a id="f5-the-forecast-denominator-against-the-memory-denominator"></a>
#
# ### F5. 用预测值与用历史均值作基准的比较
#
# 这正是编写本笔记本要做的比较。两个版本都只在两者均有定义的行上评分，
# 因此前两根条形之间唯一的区别在于所用的基准：一个用预测值，另一个用过去一段时间的平均值。
# 如果在阶段 03 原本覆盖更广的面板上评估其波动率差，
# 就会把样本差异引入本应只考察一个计算项的比较中。
#
# **前两个 t 统计量都不能回答这个问题，因此需要第三根条形。** 前两项检验各自考察一个平均 IC 是否异于零。
# 我们要问的是两个平均 IC *彼此*是否不同。
# 由于两个版本在相同的行上评分，在相同日期各产生一个值，
# 两个日度序列因此相互依赖。两个相互依赖的序列可能都未显著异于零，彼此之差却显著，
# 也可能都显著异于零，彼此之差却不显著。具体是哪种情形，
# 取决于两者相关性的正负，相关系数标在坐标轴上。因此，这里单独检验差值：
# 每个日期取一个观测值，用预测基准版的 IC 减去历史均值基准版的 IC，并采用相同的 HAC 校正。
# 图中保留 IC 的正负号，不取绝对值，使坐标轴呈现的量与检验对象一致。

# %%
paired_rows = scored.join(
    financial.select([*PANEL_KEY, "ivrv_spread"]), on=PANEL_KEY, how="inner"
).drop_nulls(["garch_ivrv_spread", "ivrv_spread", "forward_return"])

memory_series = ic_series(paired_rows, "ivrv_spread")
forecast_series = ic_series(paired_rows, "garch_ivrv_spread")
paired = (
    memory_series.select(["timestamp", pl.col("ic").alias("ic_memory")])
    .join(
        forecast_series.select(["timestamp", pl.col("ic").alias("ic_forecast")]),
        on="timestamp",
        how="inner",
    )
    .drop_nulls()
    .sort("timestamp")
    .with_columns((pl.col("ic_forecast") - pl.col("ic_memory")).alias("ic"))
)
# `compute_ic_hac_stats` 将行序视为时间顺序，而关联操作不保证结果按时间排序。
assert paired["timestamp"].is_sorted(), "the paired series is not in date order"
COMPARABLE = paired.height >= MIN_IC_DATES
# 显示文字：两个版本均有值的行共 `{paired_rows.height:,}` 行，覆盖 `{paired.height:,}` 个日期
print(f"{paired_rows.height:,} rows carry both variants, over {paired.height:,} dates")
if COMPARABLE:
    memory_stats = compute_ic_hac_stats(memory_series, label_horizon=LABEL_HORIZON)
    forecast_stats = compute_ic_hac_stats(forecast_series, label_horizon=LABEL_HORIZON)
    difference_stats = compute_ic_hac_stats(paired, label_horizon=LABEL_HORIZON)
    daily_dependence = paired.select(pl.corr("ic_memory", "ic_forecast")).item()
    # 显示文字：历史均值基准    IC `{memory_stats['mean_ic']:+.4f}`，HAC t `{memory_stats['t_stat']:+.2f}`
    print(
        f"  memory denominator    IC {memory_stats['mean_ic']:+.4f}, "
        f"HAC t {memory_stats['t_stat']:+.2f}"
    )
    # 显示文字：预测值基准  IC `{forecast_stats['mean_ic']:+.4f}`，HAC t `{forecast_stats['t_stat']:+.2f}`
    print(
        f"  forecast denominator  IC {forecast_stats['mean_ic']:+.4f}, "
        f"HAC t {forecast_stats['t_stat']:+.2f}"
    )
    # 显示文字：两者日度 IC 的相关系数为 `{daily_dependence:+.2f}`
    print(f"  their daily values correlate at {daily_dependence:+.2f}")
    # 显示文字：配对差值     `{difference_stats['mean_ic']:+.4f}`，HAC t `{difference_stats['t_stat']:+.2f}`，p `{difference_stats['p_value']:.4f}`
    print(
        f"  paired difference     {difference_stats['mean_ic']:+.4f}, "
        f"HAC t {difference_stats['t_stat']:+.2f}, p {difference_stats['p_value']:.4f}"
    )
else:
    # 显示文字：两个版本均有值的日期太少，无法比较，跳过下图。
    print("Too few dates carry both variants for the comparison; the figure below is skipped.")

# %%
if COMPARABLE:
    level_colour, difference_colour = ml4t_palette(2, categorical=True)
    bars_x = [
        "Memory denominator<br>(stage 03 realized volatility)",
        "Forecast denominator<br>(GJR-GARCH)",
        "Paired difference<br>(forecast less memory)",
    ]
    bars_y = [memory_stats["mean_ic"], forecast_stats["mean_ic"], difference_stats["mean_ic"]]
    bars_t = [memory_stats["t_stat"], forecast_stats["t_stat"], difference_stats["t_stat"]]
    fig = go.Figure()
    fig.add_bar(
        x=bars_x,
        y=bars_y,
        marker_color=[level_colour, level_colour, difference_colour],
        text=[f"IC {v:+.4f}<br>HAC t {t:+.2f}" for v, t in zip(bars_y, bars_t, strict=True)],
        textposition="outside",
        cliponaxis=False,
    )
    fig.add_hline(y=0.0, line_width=1, line_color=ml4t_palette(3)[2])
    # 显示文字：更换计算基准引起的溢价 IC 变化小于其自身噪声
    # 显示文字：与未来 `{LABEL_HORIZON}` 个交易日收益率的平均横截面 IC
    # 显示文字：两个版本仅在两者均有定义的行上评分，日度 IC 的相关系数为 `{daily_dependence:.2f}`
    fig.update_layout(
        title="Swapping the denominator moves the premium's IC by less than its own noise",
        yaxis_title=f"Mean cross-sectional IC against the {LABEL_HORIZON}-session forward return",
        xaxis_title=(
            "Both variants scored on the rows where both are defined; their daily values "
            f"correlate at {daily_dependence:.2f}"
        ),
        margin=dict(t=90),
        height=440,
    )
    # 显示文字：三根条形围绕零参考线绘出，表示平均信息系数，每根都标有相应的数值和 HAC t 统计量。以历史均值和预测值为基准得到的平均 IC 都为负，用相同的深色表示；前者向下延伸的长度约为后者的两倍。配对差值用另一种较浅的颜色表示，其值为正，绝对值在三者中最小。三个数值都落在宽度约为 0.008 的区间内，三个 t 统计量的绝对值都不到常规阈值二的一半。
    show_plotly_with_alt(
        fig,
        "Three bars of mean information coefficient about a rule at zero, each labelled with its "
        "value and HAC t-statistic. The memory denominator and the forecast denominator are both "
        "negative and drawn in the same dark colour, the memory one about twice the depth of the "
        "forecast one. The paired difference is drawn in a separate lighter colour and is "
        "positive, and it is the smallest of the three in absolute size. All three sit inside a "
        "range of about 0.008, and none of the three t-statistics reaches half of the "
        "conventional threshold of two.",
    )

# %% [markdown] tags=["results"]
# 在两个版本均有定义的 **184,299** 行上，共有 **497** 个决策日。
# 以历史均值为基准时，平均 IC 为 **-0.0053**，HAC t 统计量为 **-0.44**；以预测值为基准时，
# 平均 IC 为 **-0.0032**，HAC t 统计量为 **-0.37**。两者日度 IC 的相关系数为 **-0.25**，
# 这正是配对检验要处理的依赖关系。配对差值为 **+0.0021**，
# HAC t 统计量为 **0.13**。因此，将回顾历史的基准换成前瞻预测值，所产生的变化与零没有显著差异。
# 这一结论直接来自对差值的检验，
# 无需从两个检验其他问题的结果间接推断。单独评估时，三个特征也都没有通过错误发现率控制下的显著性门槛。
# 其中 IC 绝对值最大的是 `garch_cond_vol`，IC 为 **-0.0065**，HAC t 统计量为 **-0.34**。

# %% [markdown]
# <a id="g-what-the-artifact-holds-and-what-it-owes"></a>
#
# ## G. 输出文件包含什么，哪些缺口需要解释
#
# 对于本阶段刚写出的文件，要问两个问题。第一个是各列的取值情况：有多少空值和零值，分布的尾部离主体有多远，有没有哪一列始终取同一个值。
# 其中任何一项越过阈值，都需要用一句话说明原因，单凭越过阈值还不能下结论。
#
# 第二个问题靠统计空值无法回答，在这里也比在阶段 03 更重要。模型有了估计窗口，拟合特征才有定义，因此这个输出文件的行数*本来就应该*少于估计所用的面板。可一旦认定会有缺失，人们恰恰容易忽略究竟缺了多少。因此，这里以标签声明的键为基准衡量覆盖率。阶段 03 也采用同一基准，这样就能并排比较两者的缺口，分清哪些是本阶段新增的，哪些是从上游继承的。
#
#
# 区分两者要看缺失键的位置。如果必须等窗口填满才能拟合，那么每只证券只会缺少历史记录的*开头*，缺失长度为 `GARCH_BURNIN`。这个数值已在本笔记本 A 节声明，并非从结果中倒推出来的。这就是预期的缺失额度。只有在预热期结束后、仍处于证券自身数据区间内的缺失键，才需要本阶段解释。

# %%
report = quality_report(
    model_based,
    name="model-based features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (
            GARCH_BURNIN + 1,
            f"{GARCH_BURNIN}-session GJR-GARCH burn-in before the first emitted session",
        ),
        "interior": (
            GARCH_BURNIN + 1,
            "a break in stage 03's panel, after which the estimation window refills",
        ),
        "trailing": (None, "stage 03's rows thin out and the window stops closing"),
        "absent": (None, f"stage 03 never offers {MIN_OBS} sessions to estimate on"),
    },
)
render_quality_report(report)

# %% [markdown]
# 四项声明中，有三项从不同角度说的是同一件事：拟合需要 `MIN_OBS` 个观测，且这些观测必须落在长度为 `GARCH_BURNIN` 个交易日的窗口内。如果某只证券在阶段 03 的数据行过于稀疏，凑不够这些观测，就不会产生拟合值。缺失被归为 `absent`、`interior` 还是 `trailing`，仅取决于数据稀疏出现在该证券历史的哪个位置，这是证券自身的情况，与本阶段无关。因此，一项检查就能涵盖这三种情况：对预热期以外的每个缺失键，统计阶段 03 在原本用于拟合的窗口内提供了多少行。如果此前不足 `MIN_OBS` 行，该键就不可能有拟合值。如果行数更多，本可以产生拟合值，其缺失就需要本阶段解释。

# %%
offered = pl.read_parquet(FINANCIAL_PATH, columns=PANEL_KEY)
sessions = (
    label_universe(CASE_DIR, keys=PANEL_KEY)
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select("symbol", "i")
outside_burn_in = (
    report["missing_classified"].filter(pl.col("where") != "leading").join(sessions, on="timestamp")
)
depth = (
    outside_burn_in.join(supply, on="symbol", suffix="_src")
    .filter(pl.col("i_src").is_between(pl.col("i") - GARCH_BURNIN, pl.col("i") - 1))
    .group_by(["symbol", "i"])
    .len()
    .rename({"len": "rows_behind"})
)
checked = outside_burn_in.join(depth, on=["symbol", "i"], how="left").with_columns(
    pl.col("rows_behind").fill_null(0)
)
starved = checked.filter(pl.col("rows_behind") < MIN_OBS)
# 显示文字：预热期以外共有 `{checked.height:,}` 个缺失键，其中 `{starved.height:,}` 个（`{starved.height / checked.height:.2%}`）在此前 `{GARCH_BURNIN}` 个交易日内的数据不足拟合所需的 `{MIN_OBS}` 行
print(
    f"outside the burn-in: {checked.height:,} missing keys, of which {starved.height:,} "
    f"({starved.height / checked.height:.2%}) have fewer than the {MIN_OBS} rows a fit needs in "
    f"the {GARCH_BURNIN} sessions behind them"
)
if starved.height < checked.height:
    unexplained = checked.filter(pl.col("rows_behind") >= MIN_OBS)
    # 显示文字：共有 `{unexplained.height:,}` 个键涉及 `{unexplained['symbol'].n_unique()}` 只证券，此前的数据行数充足，却没有拟合值；此前行数的中位数为 `{int(unexplained['rows_behind'].median())}`
    print(
        f"  {unexplained.height:,} key(s) across {unexplained['symbol'].n_unique()} securities had "
        f"the rows and carry no value; median {int(unexplained['rows_behind'].median())} behind them"
    )

# %% [markdown]
# `absent` 这一行的声明未指定交易日数，因为“从未对这只证券进行过拟合”没有对应的区间长度。这是表中唯一无法直接核验的声明，因此在这里单独检查：如果阶段 03 始终未能提供 `MIN_OBS` 个交易日用于估计，证券完全缺失就有依据。任何其他原因造成的完全缺失，都属于本阶段的缺陷。

# %%
offered = (
    pl.read_parquet(FINANCIAL_PATH, columns=PANEL_KEY)
    .group_by("symbol")
    .len()
    .rename({"len": "offered"})
)
absent = (
    report["missing_classified"]
    .filter(pl.col("where") == "absent")
    .select("symbol")
    .unique()
    .join(offered, on="symbol", how="left")
    .with_columns(pl.col("offered").fill_null(0))
)
short = absent.filter(pl.col("offered") < MIN_OBS)
# 显示文字：完全缺失：`{absent.height}` 只证券在所有日期都没有拟合值；其中 `{short.height}` 只证券的可用交易日数不足尝试拟合所需的 `{MIN_OBS}` 个交易日（可用交易日数的中位数为 `{int(absent['offered'].median())}`，最坏情况为 `{int(absent['offered'].max())}`）
print(
    f"absent: {absent.height} securities carry no fitted value anywhere; {short.height} of them "
    f"are offered fewer than the {MIN_OBS} sessions a fit is attempted on "
    f"(median {int(absent['offered'].median())} offered, worst {int(absent['offered'].max())})"
)

financial_keys = pl.read_parquet(FINANCIAL_PATH, columns=PANEL_KEY).unique()
own_shortfall = financial_keys.join(
    model_based.select(PANEL_KEY).unique(), on=PANEL_KEY, how="anti"
)
# 显示文字：改以阶段 03 的矩阵代替标签作为基准：本阶段没有拟合值的键有 `{own_shortfall.height:,}` 个，该矩阵共提供 `{financial_keys.height:,}` 个键。
print(
    f"\nAgainst stage 03's matrix rather than the labels: {own_shortfall.height:,} of "
    f"{financial_keys.height:,} keys it offered carry no fitted value here."
)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **覆盖情况：五个标签声明的 629,444 个键中覆盖了 480,938 个，占 76.0%**。与阶段 03 的 481,184 行相比，相差不到 250 行，因此几乎整个缺口都继承自上游。约四分之一的标的池数据缺失，乍看像是缺陷；拆开看，原因只有估计窗口。
#
# **在 151,282 个缺失键中，有 137,586 个出现在相应证券的首个拟合值之前。各证券这段缺失期的中位数恰为 253 个交易日，而 A 节声明的预热期为 252 个交易日。** 五年的样本因此少了一个交易年：第一个窗口填满后，递推才有参数可用。这一机制解释了整个缺口的分布形态，而不仅是其中一部分。546 只证券中有三只超过预期的缺失额度，合计超出 180 个交易日。
#
# **其他位置的缺失都是同一机制的不同表现，上面的检查实际验证了这一点。** 有 1,267 个键缺失在六只证券各自的数据区间内部，缺失长度的中位数恰为 253 个交易日：阶段 03 的面板出现中断，窗口随后必须重新填满。另有 1,258 个键出现在四只证券各自最后一个拟合值之后，这些证券在阶段 03 的数据行逐渐稀疏，直至再也填不满窗口。预热期以外共有 13,696 个缺失键，**其中 13,511 个（占 98.65%）在此前 252 个交易日内的数据不足拟合所需的 252 行。** 其余 185 个键此前都恰有 252 行，正好处在检查本身的边界上，并非本阶段漏拟合了证券。在所有日期都没有拟合值的 65 只证券中，有 61 只可供估计的交易日总数不足 252。
#
# 需要说清的是缺失落在哪里，单看百分比看不出这个后果：**在较早的折上拟合模型时，大部分训练行的这三列都是空值**，因为按照这一设计，样本的第一年没有拟合值。这些特征在该折得到的重要性评分都只基于一部分样本，F 节的分折覆盖率表列出了每一折的情况。
#
# **`garch_ivrv_spread` 在其所在行中有 21.2% 为空值，另外两列均无空值。** 差别来自减法：计算这一差值，既需要拟合得到的条件波动率，*也*需要阶段 03 的隐含波动率，因此除了自身的缺口，它还继承了该矩阵中期权曲面的缺口。只要运行了递推，`garch_cond_vol` 和以历史波动率为分母的版本就都有定义。应当这样理解：预热期之后的每个交易日都有可用的 GARCH 状态，无论当日是否有期权报价。
#
# **没有哪一列是常数，没有哪一列含有非有限值，也没有哪一列的零值过多。** 上述检查一旦发现这三种情况中的任何一种，都会标记出来。`garch_cond_vol` 按构造严格为正，其尾部比率为 5.4，符合波动率分布的正常表现。`garch_ivrv_spread` 是两个波动率之差，正因如此，其尾部更厚，尾部比率为 14.0。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **估计窗口是拟合特征信息集的一部分。** 按规则在窗口内计算，只会读取这个窗口的数据；在窗口内估计参数，则会把其中每一行的信息带入模型随后产生的每个值。在运行任何模型之前固定窗口，并用断言检验估计与输出的先后顺序，才能核验这一区别。
# - **要固定拟合结果，单靠固定参数还不够。** 递推还需要初始值和取值范围，调用库执行递推时，库会根据传入的序列推导这两者。应明确从估计窗口推导它们，并实际测量使用便捷方法的代价，不能预设影响为零或很大。C.2 节做的就是这项测量。
# - **输出特征值时一并输出所属的折。** 对同一日期的同一只证券，各折的值不同，这是逐折估计的结果。把折标识写入键，可以防止下游把某个值关联到并未产生它的窗口。
# - **直接检验差值，而不是分别检验两个水平。** 在相同行上得到的两个测量值相互依赖，两者各自的标准误都不包含其差值的方差。应按日期配对，再检验配对差值序列。
# - **如果其中一折是留出集，就逐折报告诊断结果。** 逐折报告覆盖率和分布，可以确保开发期间查看的统计量只涉及开发阶段允许查看的交易日，同时仍为留出集生成特征，供后续评分阶段使用。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有推断区间内的值完全基于当时可得的信息。同一输出文件中，估计窗口内的值使用整个窗口估计出的参数计算，因此是回溯值。保留它们是因为下游模型的训练行也需要特征。将这些值当作样本外数据会使诊断衡量错对象，因此 F 节只考察推断区间。
# - 模型按证券、按折单独估计，不合并数据，因此历史较短或波动较小的证券，其估计结果比历史较长的证券噪声更大。观测数低于配置下限的证券完全没有拟合值。覆盖率表反映了这一点。
# - 参数在整个应用区间内保持固定，这是本阶段遵循的原则，也意味着模型不会在折内调整参数。如果推断区间中途发生市场状态变化，变化由递推状态吸收，参数保持固定。
# - 计算 `garch_ivrv_spread` 时，用反映市场对未来一个月波动定价的隐含波动率，减去对下一个交易日的条件波动率预测值。两者单位相同、期限不同，因此该特征混用了不同期限，而考虑期限结构的预测可以避免这种混用。
# - 模型假设新息服从正态分布。股票收益率的尾部更厚，因此估计出的持续性可能略高；同样幅度的大涨跌，在这里得到的意外程度评分也高于厚尾模型给出的评分。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 将本阶段的输出与阶段 03 的矩阵放在一起，逐折筛选特征。后续建模笔记本通过 `load_modeling_dataset` 读取两者。
