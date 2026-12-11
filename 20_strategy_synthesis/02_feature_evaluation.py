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
# <a id="feature-evaluation-across-case-studies"></a>
#
# # 各案例的特征评估
#
# **Docker 镜像**: `ml4t`
#
# 每个案例都在控制错误发现率（FDR）的前提下，对候选特征进行一轮筛选（第 7 章 §7.3 设定筛选条件，§7.4 说明如何控制 FDR），将每个特征归为 PROCEED、REVISE 或 STOP。本笔记本对照九份筛选记录，考察特征能否通过筛选，是否预示着策略在完成后续流程后也能过关。
#
# 重点在于与后续分析的衔接。§03（信号质量）和 §04（从信号到策略）都以本笔记本的发现为基础。
#
# **书中对应章节**: 第 20 章第 20.2 节。
#
# **前置条件**: 先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。每个案例都必须有 `case_studies/{cs}/evaluation/triage_ledger.parquet`（可由该案例的 `05_evaluation` 笔记本重新生成）。

# %%
# 中文说明
# 第 20 章 特征评估——比较各案例的特征筛选记录。
"""Ch20 Feature Evaluation — cross-case-study triage ledger comparison."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display

from case_studies.utils.analytics import CASE_STUDY_IDS, SHORT_NAMES, load_triage_ledger
from case_studies.utils.strategy_analysis import rank_one
from utils.paths import REPO_ROOT, get_chapter_dir
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
MAX_CASE_STUDIES = 0  # 0 = all available
# 用于与筛选记录中的 `fdr_p` 比较的 Benjamini-Hochberg 显著性水平。记录中保存的是校正后的 p 值，而非显著性标记，因此在这里设定阈值，并只应用一次。
FDR_ALPHA = 0.05

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS

# %% [markdown]
# <a id="1-load-triage-ledgers"></a>
#
# ## 1. 加载特征筛选记录
#
# 各案例的筛选记录采用相同的结构。每个候选特征占一行，包含 IC 的矩估计值、经 HAC 校正的 t 统计量、经 Benjamini-Hochberg 校正的 p 值（`fdr_p`）、各折间的符号一致性、单调性、覆盖率、取值为 {PROCEED, REVISE, STOP} 之一的筛选结论，以及说明判断依据的 `note`。
#
# 这些记录在运行时生成，未随代码仓库提供。没有这些记录，本笔记本就无从比较。因此，只要缺少一份记录，运行便会中止，以免在声称涵盖九个案例的标题下生成一张空表。


# %%
ledgers = {cs: load_triage_ledger(cs) for cs in CS_LIST}
available = [cs for cs, df in ledgers.items() if df is not None]
missing = [cs for cs in CS_LIST if cs not in available]
# 显示文字：已加载 `{len(available)}`/`{len(CS_LIST)}` 份筛选记录
print(f"Loaded {len(available)}/{len(CS_LIST)} ledgers")
if missing:
    raise FileNotFoundError(
        f"No triage ledger for {missing}. Each is written by that case study's "
        "`05_evaluation` notebook to case_studies/{cs}/evaluation/"
        "triage_ledger.parquet; run those first."
    )

# `fdr_sig` 在这里计算得出，而非直接读取。筛选记录中保存的是校正后的 p 值，若保存布尔值，就会把某个特定的 alpha 水平固化在生成的记录中。
panel = pl.concat(
    [
        df.select(
            "feature",
            "decision",
            "note",
            "case_study",
            fdr_sig=pl.col("fdr_p") < FDR_ALPHA,
        )
        for df in ledgers.values()
        if df is not None
    ],
    how="vertical_relaxed",
)

# %% [markdown]
# <a id="2-two-routes-to-proceed"></a>
#
# ## 2. 判为 PROCEED 的两条途径
#
# 特征满足两个独立条件中的任意一个，即可判为 PROCEED，具体依据记在筛选记录的 `note` 中。其一，特征在上述水平下通过 Benjamini-Hochberg（BH）检验（`fdr_significant`）。其二，特征虽未通过 BH 检验，但其 IC 达到该案例设定的效应量下限，并在足够多的折中保持同号（`stable_and_above_threshold`）。各案例分别设定下限，以平均 IC 的绝对值衡量，范围从 0.003 到 0.01。因此，第二条途径的标准按市场分别校准。设置这条途径，是因为在这样的样本量下，对几十个相关特征同时做 BH 检验，区分能力有限。仅凭效应量和稳定性，一个特征就可能值得保留到下一阶段。
#
# 因此，PROCEED 取的是两条途径的并集，并未在第一条途径上进一步收紧条件。在同一案例中，判为 PROCEED 的特征可能比经 FDR 校正后显著的特征更多。因此，下图将三项计数并列展示。如果画成堆叠条形图，就会暗示三者存在实际并不成立的嵌套关系。

# %%
funnel = (
    panel.group_by("case_study")
    .agg(
        n_candidate=pl.len(),
        n_fdr_sig=pl.col("fdr_sig").sum(),
        n_proceed=(pl.col("decision") == "PROCEED").sum(),
        n_proceed_by_fdr=((pl.col("decision") == "PROCEED") & pl.col("fdr_sig")).sum(),
    )
    .with_columns(
        n_proceed_by_stability=pl.col("n_proceed") - pl.col("n_proceed_by_fdr"),
        pct_fdr_sig=(pl.col("n_fdr_sig") / pl.col("n_candidate") * 100).round(1),
        pct_proceed=(pl.col("n_proceed") / pl.col("n_candidate") * 100).round(1),
        cs_short=pl.col("case_study").replace(SHORT_NAMES),
    )
    .sort("pct_proceed", descending=True)
)
funnel.select(
    "cs_short",
    "n_candidate",
    "n_fdr_sig",
    "n_proceed",
    "n_proceed_by_fdr",
    "n_proceed_by_stability",
    "pct_fdr_sig",
    "pct_proceed",
)

# %%
fig, ax = plt.subplots(figsize=(9, 5))
y = np.arange(funnel.height)
height = 0.26
series = [
    ("n_candidate", "candidates", COLORS["silver_muted"]),
    ("n_fdr_sig", f"clears BH-FDR at {FDR_ALPHA:.2f}", COLORS["blue_light"]),
    ("n_proceed", "PROCEED", COLORS["blue"]),
]
for offset, (col, label, color) in zip((-height, 0.0, height), series):
    ax.barh(
        y + offset,
        funnel[col].to_numpy(),
        height=height,
        color=color,
        label=label,
        edgecolor=COLORS["neutral"],
        linewidth=0.4,
    )
ax.set_yticks(y)
ax.set_yticklabels(funnel["cs_short"].to_numpy())
ax.invert_yaxis()
# 显示文字：特征数量
ax.set_xlabel("Number of features")
# 显示文字：各案例的候选特征数、经 FDR 校正后显著的特征数及判为 PROCEED 的特征数
ax.set_title("Candidate features, FDR-significant, and PROCEED, by case study")
ax.legend(loc="lower right", frameon=False)
# 显示文字：水平条形图按案例分组，分别展示候选特征数、通过 Benjamini-Hochberg 检验的特征数，以及判为 PROCEED 的特征数。在大多数案例中，PROCEED 条形都比 FDR 校正后显著的条形长，因为凭稳定性判为 PROCEED 无须达到 BH 显著性标准。
show_with_alt(
    fig,
    "Grouped horizontal bars per case study giving the candidate feature count, "
    "the number clearing Benjamini-Hochberg, and the number reaching PROCEED. "
    "The PROCEED bar exceeds the FDR-significant bar in most case studies, "
    "because the stability route to PROCEED does not require BH significance.",
)

# %% [markdown]
# 九个案例采用相同的筛选流程，但表中两列比例的可比性不同。这里采用统一的 `FDR_ALPHA`，根据各份记录中的 p 值重新计算通过 BH-FDR 检验的特征占比，因此这一列的尺度一致。PROCEED 占比则依据各份记录中的筛选结论得出，而各案例分别设定了效应量下限和符号一致性的最低要求，因此这一列没有统一尺度。下方的汇总直接由上表计算得出，无须手工填写，因此即使重新生成筛选记录，汇总也会与之保持一致。

# %% tags=["results"]
_f = funnel.sort("pct_fdr_sig", descending=True)
_none = _f.filter(pl.col("n_fdr_sig") == 0)["cs_short"].to_list()
_top = _f.row(0, named=True)
_pr = funnel.sort("pct_proceed", descending=True)
_hi, _lo = _pr.row(0, named=True), _pr.row(-1, named=True)
_stab = funnel["n_proceed_by_stability"].sum()
_total_proceed = funnel["n_proceed"].sum()
# 显示文字：在 `{funnel.height}` 个案例中，在 `{FDR_ALPHA:.2f}` 水平下通过 BH-FDR 检验的候选特征占比从 `{_f['pct_fdr_sig'].min():.1f}`% 到 `{_top['pct_fdr_sig']:.1f}`% 不等（`{_top['cs_short']}` 最高）。
# 显示文字：有 `{len(_none)}` 个案例没有任何候选特征通过该检验，分别为 `{', '.join(_none)}`。
# 显示文字：PROCEED 占比从 `{_lo['pct_proceed']:.1f}`%（`{_lo['cs_short']}`，通过数/候选数为 `{_lo['n_proceed']}`/`{_lo['n_candidate']}`）到 `{_hi['pct_proceed']:.1f}`%（`{_hi['cs_short']}`，通过数/候选数为 `{_hi['n_proceed']}`/`{_hi['n_candidate']}`）不等。共有 `{_total_proceed}` 个特征判为 PROCEED，其中 `{_stab}` 个未通过 BH 检验，但凭效应量和跨折稳定性通过了筛选，因此 PROCEED 条形可能超出 FDR 条形。
display(
    Markdown(
        f"Across {funnel.height} case studies, the share of candidate features "
        f"clearing BH-FDR at {FDR_ALPHA:.2f} runs from "
        f"{_f['pct_fdr_sig'].min():.1f} to {_top['pct_fdr_sig']:.1f} percent "
        f"({_top['cs_short']} highest). "
        + (
            f"{len(_none)} clear it for none of their candidates: {', '.join(_none)}. "
            if _none
            else ""
        )
        + f"PROCEED rates run from {_lo['pct_proceed']:.1f} percent "
        f"({_lo['cs_short']}, {_lo['n_proceed']} of {_lo['n_candidate']}) to "
        f"{_hi['pct_proceed']:.1f} percent ({_hi['cs_short']}, "
        f"{_hi['n_proceed']} of {_hi['n_candidate']}). "
        f"Of {_total_proceed} PROCEED decisions in total, {_stab} "
        "were reached on effect size and fold stability without clearing BH, "
        "which is why the PROCEED bars are not contained inside the FDR bars."
    )
)

# %% [markdown]
# 即使没有任何特征通过筛选，一个案例仍有可能训练出可用的模型。单变量 IC 衡量的是单个特征能否独立预测，而模型用所有特征联合拟合，可以利用任何单列都无法独自提供的信息组合。两种衡量方式在设计上就可能给出不同结果，因此，仅凭通过筛选的特征数为零，不能断定该市场不可预测。

# %% [markdown]
# <a id="3-forward-link-feature-survival-vs-strategy-survival"></a>
#
# ## 3. 与后续策略的联系：特征通过筛选能否预示策略也能过关
#
# 将每个案例的 PROCEED 占比分别与 §01 中所选配置在验证集和留出集上的夏普比率配对。特征筛选先于所有模型训练和回测，因此，要检验保留下来的特征越丰富是否就能产生越强的策略，这是目前最直接的方法。
#
# 这项检验的判断力有限。只有已登记回测的案例才有夏普比率，而 §01 指出，有几个案例的登记库尚在重建，目前为空。因此，下方的配对比较只有少数几个数据点，不足以支持正向或负向关系的判断。展示这项比较，是因为在这样的样本量下看不出关系，这一观察本身就值得关注，但它不足以给出定论。

# %%
mq = pl.read_parquet(OUTPUT_DIR / "measurement_quality.parquet")
forward = (
    funnel.select(["case_study", "cs_short", "pct_proceed"])
    .join(
        mq.select(
            pl.col("cs_id").alias("case_study"),
            "rank1_val_sharpe",
            "holdout_sharpe",
        ),
        on="case_study",
        how="left",
    )
    .sort("pct_proceed", descending=True)
)
forward

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
for ax, ycol, ylabel in zip(
    axes,
    ["rank1_val_sharpe", "holdout_sharpe"],
    ["Carrier validation Sharpe", "Carrier holdout Sharpe"],
):
    pts = forward.filter(pl.col(ycol).is_not_null()).to_pandas()
    ax.scatter(
        pts["pct_proceed"],
        pts[ycol],
        color=COLORS["blue"],
        s=40,
        edgecolor=COLORS["neutral"],
        linewidth=0.5,
    )
    for _, row in pts.iterrows():
        ax.annotate(
            row["cs_short"],
            (row["pct_proceed"], row[ycol]),
            fontsize=8,
            xytext=(4, 3),
            textcoords="offset points",
        )
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.7)
    # 显示文字：候选特征中判为 PROCEED 的比例（%）
    ax.set_xlabel("% candidate features in PROCEED")
    ax.set_ylabel(ylabel)
# 显示文字：各案例的特征通过率与策略夏普比率
fig.suptitle("Feature survival against strategy Sharpe, by case study")
# 显示文字：两幅散点图的横轴均为各案例中判为 PROCEED 的特征占比，左图的纵轴为验证集夏普比率，右图为留出集夏普比率。每个点都标有案例名称。图中仅列出已登记回测的案例，数量太少，看不出趋势。
show_with_alt(
    fig,
    "Two scatter panels plotting each case study's percentage of PROCEED "
    "features against its validation Sharpe on the left and its holdout Sharpe "
    "on the right, points labelled by case study. Only case studies with "
    "registered backtests appear, and they are too few to show a trend.",
)

# %% tags=["results"]
_paired = forward.filter(pl.col("holdout_sharpe").is_not_null())
_absent = forward.filter(pl.col("holdout_sharpe").is_null())["cs_short"].to_list()
# 这里使用 rank_one，而非按单一键排序。下文会写出所选案例的名称，若仅按留出集夏普比率排序，遇到并列时，公布哪个案例就取决于连接操作碰巧先输出哪一行。
_best = (
    rank_one(_paired, by="holdout_sharpe", name="cs_short").row(0, named=True)
    if _paired.height
    else None
)
# 显示文字：有留出集夏普比率的案例占 `{_paired.height}`/`{forward.height}`，其余案例没有已登记的回测
# 显示文字：在有此项数据的案例中，最高的留出集夏普比率为 `{_best['holdout_sharpe']:+.2f}`（`{_best['cs_short']}`，PROCEED 占比为 `{_best['pct_proceed']:.1f}`%）。
# 显示文字：仅凭这几个数据点，无法判断 PROCEED 占比与留出集夏普比率在排序上的对应关系是否超出了随机巧合，因此这里不作此类判断。
display(
    Markdown(
        f"{_paired.height} of {forward.height} case studies carry a holdout "
        "Sharpe; the rest have no registered backtests"
        + (f" ({', '.join(_absent)})" if _absent else "")
        + ". "
        + (
            f"Among those that do, the highest holdout Sharpe is "
            f"{_best['holdout_sharpe']:+.2f} ({_best['cs_short']}, "
            f"{_best['pct_proceed']:.1f} percent PROCEED). "
            if _best
            else ""
        )
        + "With this many points, no ordering of PROCEED rate against holdout "
        "Sharpe is distinguishable from chance, and none is claimed here."
    )
)

# %% [markdown]
# 仅凭通过筛选的特征数量，无法判断这些特征的效应相对于相应市场的交易摩擦有多大，也无法得知这些特征如何转化为头寸。§03 和 §04 分别考察这两个问题，各案例之间的差异也正是体现在这两个方面。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# - 九个案例的筛选流程相同，但参数并不完全一致。这里用统一的 alpha 水平重新计算 BH-FDR 一列，因此可以跨市场比较。PROCEED 一列采用各案例各自的效应量下限，最高下限是最低下限的三倍。因此，PROCEED 占比的差异同时反映了市场差异和下限差异，不能单独归因于其中任何一项。
# - 判为 PROCEED 的特征来自两条途径，取两者的并集：一是达到 BH 显著性标准，二是同时满足效应量和跨折稳定性要求。把 PROCEED 理解为比 BH 显著性更严格的标准，就颠倒了二者的关系，也会高估筛选的严格程度。
# - 单变量 IC 和联合预测回答的是不同的问题。即使没有任何单个特征通过 BH 检验，案例仍可能训练出可用的模型。这反映了两种检验本身的性质，不能据此判断市场是否可预测。
# - 特征能否通过筛选，是否预示着策略也能过关，这里尚无定论。目前有留出集回测的案例太少，这项比较不足以作出判断。本笔记本明确指出了这一点，没有从五个数据点中推断趋势。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 各案例的筛选记录由各自的 `05_evaluation` 笔记本重新生成，不随本仓库进行版本管理。重新运行这些笔记本时，此处的数值也会随之更新。本笔记本没有锁定某一次生成的结果。
# - BH-FDR 将所有候选特征视为同一组检验，但候选特征之间高度相关，例如收益率窗口相互重叠，不同的波动率指标也彼此相关。因此，有效的独立检验数少于记录行数，校正较为保守。这也是允许特征凭稳定性判为 PROCEED 的部分原因。
# - 与后续策略表现对照时，每个案例只比较一个选定配置，没有比较多个配置的表现分布。因此，比较结果也带有 §01 在 `measurement_quality.parquet` 中记录的配置选择不确定性。
