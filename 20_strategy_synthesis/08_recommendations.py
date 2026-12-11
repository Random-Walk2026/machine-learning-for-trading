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
# <a id="strategy-recommendations"></a>
#
# # 策略建议
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本作出最终判断：从信号检测一路走到留出集验证，哪些案例通过了完整流程，哪些案例没有通过，又是为什么？
#
# 这里每项关卡结果和指标都来自 NB01–NB05 生成的数据。只有持有至到期（HTM）的成本逐层扣减数字（复现 htm_cost_sensitivity.parquet），以及标普 500 期权的成本处理方式，是直接固定在代码中的。
#
# **学习目标**：
# - 跟踪 9 个案例通过各流水线关卡时的逐阶段淘汰过程
# - 将失败原因区分为信号、实施和证据质量三类
# - 找出与能否通过完整流程相关的结构性特征
#
# **教材对应内容**：第 20 章第 20.9 节（首次研究迭代
# 之后的步骤），其中图 20.18 即为此处的逐阶段淘汰漏斗
#
# **先修内容**：运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。其读取的留出期记录来自各案例自己的留出集笔记本，由各案例生成。

# %%
# 中文说明
# 第 20 章 NB06：根据流水线数据形成最终建议。
"""Ch20 NB06 — Final recommendations derived from pipeline data."""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import FancyBboxPatch, Patch

from utils.paths import get_chapter_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %%
MAX_SYMBOLS = 0

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}
NASDAQ_ID = "nasdaq100_microstructure"

# %% [markdown]
# <a id="1-load-pipeline-data"></a>
#
# ## 1. 加载流水线数据
#
# 所有数据都来自 NB01（综合汇总），下面读取的 `holdout_results.parquet` 也由它写出。这里的判断以数据所展示的结果为限。

# %%
synthesis = json.load((OUTPUT_DIR / "all_synthesis.json").open())

# 基于注册表的留出期结果（比综合汇总 JSON 更新）
holdout_df = pl.read_parquet(OUTPUT_DIR / "holdout_results.parquet")
holdout_map = {row["cs_id"]: row for row in holdout_df.iter_rows(named=True)}

# 显示文字：已加载 `{len(synthesis)}` 个案例的综合结果
print(f"Loaded synthesis for {len(synthesis)} case studies")
# 显示文字：有留出期结果的案例数：`{holdout_df.height}`
print(f"Holdout results for {holdout_df.height} case studies")

missing_holdout = sorted(set(synthesis) - set(holdout_map))
if missing_holdout:
    # 显示文字：以下案例没有留出期记录：
    # 显示文字：下文将这些案例归为缺乏留出期证据。证据缺失与未通过关卡是不同的结论，表中分别列示。
    print(
        "\nNo holdout row for: "
        + ", ".join(DISPLAY_NAMES.get(cs, cs) for cs in missing_holdout)
        + "\nEach is classified below as lacking holdout evidence rather than as having failed "
        "a gate. The two are different conclusions and the table keeps them apart."
    )

# %% [markdown]
# <a id="2-stage-attrition-funnel"></a>
#
# ## 2. 逐阶段淘汰漏斗
#
# 这是本篇分析的核心。从 9 个案例出发，逐关跟踪有多少个留下，并在每个阶段点名哪些案例出局，以及出局的原因。
#
# 关卡按顺序累计：只有通过此前所有关卡，案例才计入下一阶段。NB01 的漏斗使用同一套关卡（见 `01_aggregate_synthesis` 中“Stage Attrition Funnel／逐阶段淘汰漏斗”一节），但按阶段*独立*计数，便于观察哪一关过滤最多，不能用来判断哪些案例能从头走到尾。因此 NB01 的阶段独立计数可能高于这里的累计计数。

# %%
# 根据流水线证据构建逐关淘汰数据
stages = []

# 第 0 关：全部案例进入流程
all_cs = list(synthesis.keys())
stages.append(("Start", set(all_cs)))

# 第 1 关：IC 为正（最佳模型族 IC > 0）
positive_ic = set()
for cs, data in synthesis.items():
    models = data["pipeline_summary"]["models"]
    best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
    if best_ic > 0:
        positive_ic.add(cs)
stages.append(("Positive IC", positive_ic))

# %% [markdown]
# **第 2 关——验证期夏普比率为正。** 此关读取入选机器学习配置的验证期夏普比率，不使用风险阶段的基准夏普比率。不适用风险阶段的案例，其后者为空，例如采用持有至到期的 sp500_options、采用向量化路径的 us_firm_characteristics，以及尚未完成集成策略成本与风险环节的 nasdaq。如果用后者，就会在验证关因一个原本不适用的阶段而误删案例。

# %%
positive_val_sharpe = set()
for cs in positive_ic:
    bt = synthesis[cs]["pipeline_summary"].get("backtest", {})
    val_sr = bt.get("ml_sharpe")
    # 每个案例均应接受验证。只有入选配置的验证夏普比率确实不为正时才淘汰（外汇货币对，验证值 −0.004）。
    if val_sr is None or val_sr > 0:
        positive_val_sharpe.add(cs)
stages.append(("Val Sharpe > 0", positive_val_sharpe))

# %% [markdown]
# **第 3 关——交易成本。** 扣除该案例实际成本水平后，净夏普比率必须保持为正。若常规成本阶段不适用，案例直接通过：sp500_options 使用 §18.8 中期权自身的买卖报价核算方式，无须进行以基点计的成本扫描。只有某阶段确实适用且结果确实不利，才由该关淘汰案例。

# %%
cost_surviving = set()
for cs in positive_val_sharpe:
    costs = synthesis[cs]["pipeline_summary"]["costs"]
    if costs.get("not_applicable_reason"):
        cost_surviving.add(cs)
        continue
    net_sr = costs.get("net_sharpe_at_actual")
    if costs.get("survives_costs") and net_sr is not None and net_sr > 0:
        cost_surviving.add(cs)
stages.append(("Cost Survival", cost_surviving))

# 第 4 关：留出集检验（留出期夏普比率 > 0）
holdout_passing = set()
for cs in cost_surviving:
    ho = holdout_map.get(cs, {})
    ho_sharpe = ho.get("holdout_sharpe")
    if ho_sharpe is not None and ho_sharpe > 0:
        holdout_passing.add(cs)
stages.append(("Holdout SR > 0", holdout_passing))

# %% [markdown]
# **第 5 关——加入风控后仍有策略优势，而且不确定性证据足以支持面向部署的归类。** 与成本关类似，风险阶段不适用时直接通过。sp500_options 的原因是持有至到期的结构；us_firm_characteristics 则因为其向量化路径已移除组合风控叠加。

# %%
all_gates_pass = set()
for cs in holdout_passing:
    if cs == NASDAQ_ID:
        # 固定配置的点估计为正，但修正后的验证区间和留出区间均跨过零。大范围成本与风险参数扫描也推迟到 v3.1，因此该配置无法通过证据关。
        continue
    risk = synthesis[cs]["pipeline_summary"].get("risk", {})
    if risk.get("not_applicable_reason"):
        all_gates_pass.add(cs)
        continue
    managed_sr = risk.get("managed_sharpe")
    if managed_sr is not None and managed_sr > 0:
        all_gates_pass.add(cs)
stages.append(("Evidence ready", all_gates_pass))

# 打印漏斗
# 显示文字：=== 逐阶段淘汰漏斗 ===
print("=== Stage Attrition Funnel ===\n")
for i, (name, passing) in enumerate(stages):
    dropped = stages[i - 1][1] - passing if i > 0 else set()
    dropped_names = [DISPLAY_NAMES.get(c, c) for c in sorted(dropped)]
    n = len(passing)
    bar = "█" * n + "░" * (9 - n)
    drop_str = f"  dropped: {', '.join(dropped_names)}" if dropped_names else ""
    print(f"  {name:20s} {bar} {n}/9{drop_str}")

# %% [markdown]
# <a id="stage-attrition-waterfall"></a>
#
# ### 逐关淘汰瀑布图
#
# 这是第 20 章最重要的一张图，展示累计通过流水线的比例，并标出每个淘汰案例。

# %%
stage_names = [s[0] for s in stages]
stage_counts = [len(s[1]) for s in stages]

fig, ax = plt.subplots(figsize=(12, 6))

# 瀑布图条柱
colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(stage_names)))
bars = ax.bar(
    range(len(stage_names)), stage_counts, color=colors, edgecolor="white", linewidth=1.5, width=0.7
)

# 标注通过数量与淘汰案例
for i, (bar, count) in enumerate(zip(bars, stage_counts, strict=False)):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.15,
        str(count),
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=14,
    )

    if i > 0:
        dropped = stages[i - 1][1] - stages[i][1]
        if dropped:
            dropped_names = [DISPLAY_NAMES.get(c, c) for c in sorted(dropped)]
            delta = stage_counts[i - 1] - count
            # 显示淘汰注释
            ax.annotate(
                f"−{delta}: {', '.join(dropped_names)}",
                xy=(i - 0.5, (stage_counts[i - 1] + count) / 2),
                fontsize=7.5,
                color=COLORS["negative"],
                ha="center",
                va="center",
                style="italic",
            )

ax.set_xticks(range(len(stage_names)))
ax.set_xticklabels(stage_names, rotation=30, ha="right", fontsize=10)
# 显示文字：剩余案例数
ax.set_ylabel("Case Studies Remaining")
ax.set_ylim(0, 10.5)
ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.5)
# 显示文字：通过五个关卡后各自剩余的案例数
# 显示文字：每根柱子标有数量，相邻柱子之间的下降处标出退出的案例
add_message_title(
    ax,
    "Case studies remaining after each of the five gates",
    subtitle="Each bar is annotated with the count; the drop between bars names who left",
)
# 显示文字：每个流水线关卡对应一根柱，从左到右依序排列，每根标注到该阶段仍通过的案例数。柱高向右呈阶梯式下降，不会回升。相邻柱间用斜体标出在该关退出的案例。
show_with_alt(
    fig,
    "A bar per pipeline gate, left to right in pipeline order, each labelled with the number "
    "of case studies still passing at that point. The bars step down from left to right and "
    "never recover, and the gap between consecutive bars carries an italic note naming the "
    "case studies dropped there.",
)

# %% [markdown]
# 瀑布图统计九个案例中有多少通过每一道累计关卡，也逐关列出淘汰名单。按流水线顺序，五关对同一策略分别发问：预测的信息系数是否为正，入选配置的验证期夏普比率是否为正，策略能否承受所在市场的成本，留出期夏普比率是否为正，以及这些留出证据是否足够强、可以据以行动。

# %% [markdown]
# <a id="3-exclusion-taxonomy"></a>
#
# ## 3. 排除原因分类
#
# 未通过完整流程的每个案例至少对应一种排除原因。这里将这些原因归入三大类，并**根据数据**分配类别，避免预设固定标签。


# %%
def classify_exclusions():
    # 中文说明
    # 按排除原因对各案例在流水线中的失败分类。
    """Classify each case study's pipeline failures into exclusion categories."""
    # 由数据决定排除类别
    exclusions: dict[str, list[dict]] = defaultdict(list)

    for cs, data in synthesis.items():
        display = DISPLAY_NAMES.get(cs, cs)
        models = data["pipeline_summary"]["models"]
        costs = data["pipeline_summary"]["costs"]
        risk = data["pipeline_summary"].get("risk", {})
        ho = holdout_map.get(cs, {})

        best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
        ho_sharpe = ho.get("holdout_sharpe")
        ho_ic = ho.get("holdout_ic")
        net_sr = costs.get("net_sharpe_at_actual")
        survives = costs.get("survives_costs", False)
        managed_sr = risk.get("managed_sharpe")
        worst_dd = risk.get("worst_drawdown_pct", 0)

        # 信号无效
        if best_ic <= 0:
            exclusions["No detectable signal"].append(
                {"cs": display, "detail": f"Best IC = {best_ic:.4f}"}
            )
        elif net_sr is not None and net_sr <= 0 and survives is False:
            exclusions["Insufficient edge after costs"].append(
                {"cs": display, "detail": f"IC = {best_ic:.4f} but net SR = {net_sr:.2f}"}
            )
        elif (
            best_ic > 0
            and net_sr is not None
            and net_sr > 0
            and ho_sharpe is not None
            and ho_sharpe <= 0
        ):
            # 有预测信号，验证期夏普比率也为正，但留出期表现崩塌。
            pass  # 将由下方的 holdout_collapse 捕捉

        # 留出期表现崩塌
        if ho_sharpe is not None and ho_sharpe <= 0 and cs in positive_val_sharpe:
            exclusions["Holdout collapse"].append(
                {"cs": display, "detail": f"Val SR → Holdout SR = {ho_sharpe:.2f}"}
            )
        elif ho_sharpe is None and cs in positive_val_sharpe:
            exclusions["Holdout not available"].append(
                {"cs": display, "detail": "Degenerate or missing holdout predictions"}
            )

        # 实施不可行
        if cs == "sp500_options":
            exclusions["Net-negative under realistic costs"].append(
                {
                    "cs": display,
                    "detail": "HTM cost cascade max Sharpe = -0.28 at 20% half-spread fraction; net Sharpe negative across the full cascade (-0.47 at 50%, -0.72 at 100%)",
                }
            )

        if abs(worst_dd) > 50:
            exclusions["Unacceptable drawdown"].append(
                {"cs": display, "detail": f"Max DD = {worst_dd:.0f}%"}
            )

        # 留出区间覆盖零，说明这个窗口无法将该策略与没有优势的策略区分开来。这与明确未通过某一关含义不同。代码直接读取各行，因此能列出实际符合该情况的案例，无须事先指定某一个。
        if not ho:
            exclusions["No holdout evidence"].append(
                {"cs": display, "detail": "No holdout row in the registry"}
            )
        elif (
            ho.get("holdout_sharpe_ci_lo") is not None
            and ho.get("holdout_sharpe_ci_hi") is not None
            and ho["holdout_sharpe_ci_lo"] < 0 < ho["holdout_sharpe_ci_hi"]
        ):
            exclusions["Statistically unresolved"].append(
                {
                    "cs": display,
                    "detail": (
                        f"Holdout Sharpe {ho['holdout_sharpe']:+.3f}, interval "
                        f"[{ho['holdout_sharpe_ci_lo']:+.3f}, "
                        f"{ho['holdout_sharpe_ci_hi']:+.3f}] spans zero"
                    ),
                }
            )
    return exclusions


# %%
exclusions = classify_exclusions()

# 合并为上层类别
BUCKETS = {
    "Signal Invalidity": [
        "No detectable signal",
        "Insufficient edge after costs",
        "Positive IC but no stable Sharpe",
        "Cadence-horizon mismatch",
    ],
    "Implementation Infeasibility": [
        "Net-negative under realistic costs",
        "Unacceptable drawdown",
    ],
    "Evidence-Quality Failure": [
        "Holdout collapse",
        "Holdout not available",
        "Unreproducible model",
        "Statistically unresolved",
    ],
}

# 显示文字：=== 排除原因分类 ===
print("=== Exclusion Taxonomy ===\n")
for bucket, types in BUCKETS.items():
    active_types = [(t, exclusions[t]) for t in types if exclusions[t]]
    if not active_types:
        continue
    print(f"  {bucket}")
    for excl_type, cases in active_types:
        print(f"    • {excl_type}")
        for case in cases:
            print(f"      – {case['cs']}: {case['detail']}")
    print()

# %% [markdown]
# 将原因分为三组，便于记忆，也更容易据此采取下一步措施：
#
# - **信号无效**表示预测问题本身不成立。无论怎样改进交易实现，都无法补足缺失的信号。
# - **实施不可行**表示信号存在，但成本、回撤等现实约束阻碍部署。
# - **证据质量不足**表示结果不够可信：可能是留出集推翻了信号，也可能是评估基础设施存在缺口。
#
# 分类用于诊断案例*为什么*失败，不用于给案例打分。每种失败模式对应不同的第二轮研究方向。

# %% [markdown]
# <a id="4-pipeline-evidence-summary"></a>
#
# ## 4. 流水线证据汇总
#
# 对每个案例，逐项报告流水线产生的事实证据：验证期 IC 是否为正、能否承受成本扫描、留出期夏普比率是否为正、风控后的夏普比率是否为正，以及留出期衰减是否低于百分之五十。这里列出观测事实，把数字集中在一起，方便读者根据自身需要赋予不同权重，而不直接给出部署分类标签。


# %%
def build_evidence_profile():
    # 中文说明
    # 各案例在流水线各关的事实证据。
    #
    # 报告五个关卡级布尔值（IC 为正、能承受成本、留出期夏普为正、风控后夏普为正、留出期衰减 < 50%）及其基础数字。证据按观测值报告，不另给笼统的“结果”标签。
    """Per-case-study factual evidence across the pipeline gates.

    Reports five gate-level booleans (positive IC, survives costs, positive
    holdout Sharpe, positive risk-managed Sharpe, holdout decay < 50%) plus
    the underlying numbers. No categorical "outcome" label is assigned —
    the evidence is reported as observations.
    """
    rows = []
    for cs, data in synthesis.items():
        display = DISPLAY_NAMES.get(cs, cs)
        models = data["pipeline_summary"]["models"]
        costs = data["pipeline_summary"]["costs"]
        risk = data["pipeline_summary"].get("risk", {})
        ho = holdout_map.get(cs, {})

        best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
        ho_sharpe = ho.get("holdout_sharpe")
        net_sr = costs.get("net_sharpe_at_actual")
        managed_sr = risk.get("managed_sharpe")

        positive_ic = best_ic > 0
        cost_na = bool(costs.get("not_applicable_reason"))
        risk_na = bool(risk.get("not_applicable_reason"))
        survives_costs = bool(costs.get("survives_costs", False))
        positive_holdout = ho_sharpe is not None and ho_sharpe > 0
        positive_managed = managed_sr is not None and managed_sr > 0

        backtest = data["pipeline_summary"].get("backtest", {})
        val_sharpe = backtest.get("ml_sharpe") or 0
        if val_sharpe > 0 and ho_sharpe is not None:
            holdout_decay = (val_sharpe - ho_sharpe) / val_sharpe
        else:
            holdout_decay = None
        modest_decay = holdout_decay is not None and holdout_decay < 0.50
        evidence_resolved = cs != NASDAQ_ID

        # 以已通过数／适用数统计关卡。不适用的阶段同时从分子和分母排除，不算失败，因此不会因为标准策略本来就不运行某个阶段而受罚。
        gate_flags = [
            (True, positive_ic),
            (not cost_na, survives_costs),
            (True, positive_holdout),
            (not risk_na, positive_managed),
            (True, modest_decay),
            (True, evidence_resolved),
        ]
        gates_passed = sum(1 for appl, passed in gate_flags if appl and passed)
        gates_applicable = sum(1 for appl, _ in gate_flags if appl)

        cs_exclusions = []
        for excl_type, cases in exclusions.items():
            for case in cases:
                if case["cs"] == display:
                    cs_exclusions.append(excl_type)

        rows.append(
            {
                "case_study": display,
                "gates_passed": gates_passed,
                "gates_applicable": gates_applicable,
                "positive_ic": positive_ic,
                "survives_costs": survives_costs,
                "positive_holdout": positive_holdout,
                "positive_managed": positive_managed,
                "modest_decay": modest_decay,
                "evidence_resolved": evidence_resolved,
                "best_ic": round(best_ic, 4),
                "holdout_sharpe": round(ho_sharpe, 2) if ho_sharpe is not None else None,
                "net_sharpe": round(net_sr, 2) if net_sr is not None else None,
                "managed_sharpe": round(managed_sr, 2) if managed_sr is not None else None,
                "holdout_decay": round(holdout_decay, 2) if holdout_decay is not None else None,
                "exclusions": "; ".join(cs_exclusions) if cs_exclusions else "—",
                "top_family": ho.get("family", "—") if ho else "—",
            }
        )
    return pl.DataFrame(rows).sort(["gates_passed", "best_ic"], descending=[True, True])


# %%
evidence_df = build_evidence_profile()


def _fmt(v, spec=".2f"):
    return format(v, spec) if v is not None else "n/a"


# 显示文字：=== 流水线证据汇总 ===
print("=== Pipeline Evidence Summary ===\n")
print(
    f"{'Case Study':22s} {'Gates':>6s}  {'Best IC':>8s}  {'HO SR':>7s}  {'Net SR':>7s}  {'Mgd SR':>7s}  {'Decay':>6s}  Exclusions"
)
print("─" * 110)
for row in evidence_df.iter_rows(named=True):
    gates = f"{row['gates_passed']}/{row['gates_applicable']}"
    ic = f"{row['best_ic']:+.4f}"
    decay = f"{row['holdout_decay']:.0%}" if row["holdout_decay"] is not None else "n/a"
    print(
        f"{row['case_study']:22s} {gates:>6s}  {ic:>8s}  "
        f"{_fmt(row['holdout_sharpe']):>7s}  {_fmt(row['net_sharpe']):>7s}  "
        f"{_fmt(row['managed_sharpe']):>7s}  {decay:>6s}  {row['exclusions']}"
    )

# 以表格显示
evidence_df.select(
    "case_study",
    "gates_passed",
    "top_family",
    "best_ic",
    "holdout_sharpe",
    "net_sharpe",
    "managed_sharpe",
    "holdout_decay",
    "exclusions",
)

# %% [markdown]
# <a id="5-structural-features-and-gate-passage"></a>
#
# ## 5. 结构性特征与关卡通过情况
#
# 淘汰漏斗说明案例是在哪一关出局。本节进而探问：哪些结构性特征与通过全部关卡有关？

# %%
# 为每个案例构建结构性特征
structural_rows = []
for cs, data in synthesis.items():
    meta = data["meta"]
    models = data["pipeline_summary"]["models"]
    costs = data["pipeline_summary"]["costs"]
    ho = holdout_map.get(cs, {})

    best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
    ho_sharpe = ho.get("holdout_sharpe")

    passes_all_gates = (
        ho_sharpe is not None
        and ho_sharpe > 0
        and costs.get("survives_costs", False)
        and cs != "sp500_options"  # 已知证据问题：买卖价差吞噬信号优势
        and cs != NASDAQ_ID  # 固定配置的区间跨过零，大范围参数网格留待后续
    )

    structural_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "asset_class": meta.get("asset_class", "unknown"),
            "frequency": meta.get("frequency", "unknown"),
            "universe_size": meta.get("universe_size", 0),
            "best_val_ic": best_ic,
            "holdout_sharpe": ho_sharpe,
            "passes_all_gates": passes_all_gates,
            "top_family": ho.get("family", "unknown") if ho else "unknown",
            "cost_bps": costs.get("actual_bps", 0),
        }
    )

struct_df = pl.DataFrame(structural_rows)

# %%
# 分析：哪些结构性特征与关卡通过有关？
full_pass = struct_df.filter(pl.col("passes_all_gates"))
gate_miss = struct_df.filter(~pl.col("passes_all_gates"))

# 显示文字：=== 结构分析：全部通过与至少一关未过 ===
print("=== Structural Analysis: Full-Gate Pass vs Gate Miss ===\n")
# 显示文字：全部通过（`{full_pass.height}`）：`{', '.join(full_pass['case_study'].to_list())}`
print(f"All gates pass ({full_pass.height}): {', '.join(full_pass['case_study'].to_list())}")
# 显示文字：至少一关未过（`{gate_miss.height}`）：`{', '.join(gate_miss['case_study'].to_list())}`
print(f"At least one miss ({gate_miss.height}): {', '.join(gate_miss['case_study'].to_list())}")

if full_pass.height > 0 and gate_miss.height > 0:
    pass_ic = full_pass["best_val_ic"].mean()
    miss_ic = gate_miss["best_val_ic"].mean()
    # 显示文字：平均验证 IC：全部通过为 `{pass_ic:.4f}`，至少一关未过为 `{miss_ic:.4f}`
    print(f"\nMean validation IC — full pass: {pass_ic:.4f}, gate miss: {miss_ic:.4f}")

    # 频率分布
    print("\nFrequency distribution:")
    for freq in struct_df["frequency"].unique().sort().to_list():
        n_pass = full_pass.filter(pl.col("frequency") == freq).height
        n_miss = gate_miss.filter(pl.col("frequency") == freq).height
        # 显示文字：`{freq:12s}`：`{n_pass}` 个全部通过，`{n_miss}` 个至少一关未过
        print(f"  {freq:12s}: {n_pass} full-pass, {n_miss} gate-miss")

    # 首选模型族分布
    # 显示文字：排名第一的模型族：
    print("\nRank-1 model family:")
    for fam in struct_df["top_family"].unique().sort().to_list():
        n_pass = full_pass.filter(pl.col("top_family") == fam).height
        n_miss = gate_miss.filter(pl.col("top_family") == fam).height
        total = n_pass + n_miss
        if total > 0:
            print(f"  {fam:18s}: {n_pass}/{total} full-pass ({100 * n_pass / total:.0f}%)")

# %% [markdown]
# 此处将九个案例分成全部通过与至少一关未过两组，然后从三方面比较：各组的平均验证 IC，以及按再平衡频率、按入选模型族分别细分的通过与未通过数量。这里是二元划分，只能看出某案例是否在某处未通过，无法说明究竟走到哪一步。具体在哪一关出局，应看上方瀑布图。这三种视角考察的是，能否通关与信号强度、市场结构特征或模型选择是否相关。
#
# 若案例的留出期置信区间跨过零，上面的排除表会将该区间与点估计并列显示。如此宽的区间，只说明留出窗口无法分辨策略相对零优势是否具有优势，不能据此判定策略确实无效。

# %% [markdown]
# <a id="6-evidence-snapshot"></a>
#
# ## 6. 证据概览
#
# 简要列出各案例在流水线末端的主要数字。先按通过关卡数降序排列，再按最佳 IC 排序。

# %%
# 显示文字：=== 证据概览 ===
print("=== Evidence Snapshot ===\n")
# 显示文字：`{'Case Study':25s}` `{'Gates':>6s}` `{'Top Family':12s}` `{'Managed SR':>10s}` `{'Net SR':>10s}` `{'HO SR':>10s}`  主要排除原因
print(
    f"{'Case Study':25s} {'Gates':>6s} {'Top Family':12s} {'Managed SR':>10s} {'Net SR':>10s} {'HO SR':>10s}  Primary Exclusion"
)
print("─" * 110)

for row in evidence_df.iter_rows(named=True):
    ho_str = f"{row['holdout_sharpe']:.2f}" if row["holdout_sharpe"] is not None else "n/a"
    net_str = f"{row['net_sharpe']:.2f}" if row["net_sharpe"] is not None else "n/a"
    managed_str = f"{row['managed_sharpe']:.2f}" if row["managed_sharpe"] is not None else "n/a"
    gates = f"{row['gates_passed']}/{row['gates_applicable']}"
    excl = row["exclusions"][:40] if row["exclusions"] != "—" else "—"
    print(
        f"{row['case_study']:25s} {gates:>6s} {row['top_family']:12s} {managed_str:>10s} {net_str:>10s} {ho_str:>10s}  {excl}"
    )

# %% [markdown]
# <a id="7-ensembles-a-chapter-end-note"></a>
#
# ## 7. 关于集成策略的章末说明
#
# 一个自然的后续问题是：在每个案例中等权混合前三名配置，能否以峰值夏普比率小幅下降为代价，提高不同验证折间的稳定性？这一实验在本笔记本外进行，使用各折的收益序列，而非本轮多数案例在注册表中为入选配置保存的各折夏普摘要。研究发现记录于教材正文。
#
# 结果尚未登记，因为本轮任务不包括给集成策略与已入选的单模型配置进行对照评分。本节末尾的“下一轮迭代”清单已列入这项工作。
#
# NASDAQ-100 是本版本限定范围内的例外：由于验证结果的不确定区间重叠，其集成配置在留出集评分前就已固定，以实现分散。经修正的线性模型留出结果仅供对照，不可用于重新挑选配置，也不能将集成策略说成事后补救。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **漏斗展示了整个过程**：从 9 个案例起步，流水线逐关缩小通过者的集合。各关排除案例的理由并不相同。
#
# 2. **信号是必要条件，但并不充分**：正信息系数表明预测问题存在某种结构。它能否承受成本、能否延续到留出窗口、能否经得起证据质量检查，由后面各关分别考察。
#
# 3. **成本对所有策略都形成现实约束**：策略须跨过的成本门槛由其交易工具决定，并不随信号强弱而变。该关检验的是优势与成本之比，不能只看 IC。
#
# 4. **失败模式各有区别**：排除分类识别出信号无效、实施不可行、证据质量不足三种结构性原因。每一种都指向不同的第二轮研究应对方式。
#
# 5. **证据质量不能只看最醒目的夏普比率**：解读风控后的夏普比率，应联系取得该结果时的成本环境及随后的留出表现。上方的证据概览为每个案例并列这三项，所以即便夏普比率可观，只要成本逐层扣减后优势消失，或留出期发生反转，也能一起看见。
#
# 6. **完整流程比任何单个模型更重要**：从数据到留出验证的整条路径决定案例能产生什么证据，因此上文将预测模型排名（第 11-15 章）与通过关卡数（第 16-20 章）分别呈现。
#
# <a id="what-comes-next"></a>
#
# ## 下一步
#
# 这九个案例使用公开的低频市场数据和起步模型配置。上面的漏斗报告了流水线每一关的实际产出。本章提出的是一套方法，供实务研究者检验候选策略是否有效，未将这些案例作为可以立即部署的策略清单。
#
# 在同一工作流程内，下一轮可从这些方面入手：
#
# - **改进标签**：各案例的 `model_analysis` 笔记本分别比较期限选择、缩尾处理以及分类与回归的问题设定。下一轮可系统搜索这些标签维度。
# - **特征工程**：案例共享通用的金融特征。自然的下一步是加入领域专有特征，例如 NQ100 的订单流、CME 的持有收益动态、加密资产的资金费率结构，并在同一轮初筛和留出验证协议下检验。
# - **模型调优**：本轮刻意使用较小的超参数网格。下轮可对通过留出关的模型族集中投入更大的搜索预算。
# - **构建集成模型**：`model_analysis` 笔记本报告各案例不同模型族之间的预测相关性。简单平均集成是一个候选方案，有望在平均 IC 不变的前提下降低方差。
# - **策略设计**：本轮用少数配置方法测试基本多空策略。同一流水线还可评估行业约束、按市场状态调整、动态仓位管理和多期限混合等维度。
#
# 这套流程的价值在于可复现、可审计，且能应用于新数据、新市场和新假设；单条入选配置记录上的具体数字只是这次执行得到的结果。
