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
# <a id="cross-case-study-feature-evaluation-summary"></a>
#
# # 各案例的特征评估汇总
#
# **第 8 章：特征工程**
# **对应小节**：8.6，组合特征与控制搜索范围
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 本笔记本汇集并展示全部 9 个资产类别案例中构造的特征，以及模型注册表中每个案例最高的 IC。由此可以看到：
#
# - **特征数量与特征族**：每个案例的特征空间有多大。
# - **各案例的最佳 IC**（来自模型注册表）：各个资产类别中，表现最好的模型族具有多强的预测力。
# - **跨资产规律**：哪些特征族可跨市场使用，哪些只适用于个别资产类别。
#
# 经 HAC 调整的显著性，以及通过 BH-FDR 多重检验校正的特征数，都在各个案例上游的 `13_model_analysis.py` 中计算。本笔记本读取并展示已有结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 比较不同资产类别中特征的预测能力。
# 2. 从结果中读出各案例在注册表中的最高 IC，以及特征空间的大小。
# 3. 找出可跨市场通用的特征族，以及各资产专有的特征族。
# 4. 理解可交易标的集合的规模（广度）与 IC 大小如何相互作用。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 各案例的特征工程笔记本必须已生成 `data/features/financial.parquet`。
# - 如果某个案例的 `features/` 目录中尚无面板数据，该案例显示为“待生成”（awaiting）。如果当前检出的代码根本没有接入某个案例，就无法判断它与一个空案例有何区别；这时程序将拒绝继续，以免仅按可见案例给出一个看似完整的范围。

# %%
# 中文说明
# 各案例的特征评估汇总。
"""Cross-case-study feature evaluation summary."""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from plotly.subplots import make_subplots

from utils.paths import display_path, get_case_study_dir
from utils.style import (  # 导入 utils.style 会注册 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
# 控制数据规模的参数（Papermill 会在测试时覆盖它们，读者看到的是正式运行时采用的值）
START_DATE = None  # 使用完整数据集

# %% [markdown]
# <a id="load-feature-data"></a>
#
# ## 载入特征数据
#
# 扫描所有案例的 `data/features/` 目录，寻找特征工程笔记本生成的 `financial.parquet`。通过读取表结构统计特征数量，并在案例之间比较。

# %%
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto Perps",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firm Chars",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# 用于标识记录的列，不计为特征
_ID_COLS = {"timestamp", "symbol", "product", "stock_id", "instrument_id", "date", "asset"}


def resolve_feature_panel(case_study_id: str) -> tuple[str, Path]:
    # 中文说明
    # 定位某个案例构造的特征面板，并报告当前状态。
    #
    # 案例将特征写入 ``<case_dir>/features/``（命名约定文档将它列在 ``data/features/`` 下，但当前案例布局直接写入 ``features/``）。工作树通过符号链接接入该目录，因此目录不存在和目录为空是两种不同的情况：
    #
    # ``readable``     面板已存在于磁盘上，可以扫描。
    # ``awaiting``     ``features/`` 目录存在，但尚无 ``financial.parquet``，说明案例还未发布特征面板。
    # ``unreachable``  ``features/`` 目录本身不存在，当前检出未接入此案例，无法报告其是否已发布面板。
    """Locate a case study's engineered feature panel and say what state it is in.

    Case studies materialize features under ``<case_dir>/features/`` (the
    naming-conventions doc lists this under ``data/features/``, but the current
    case-study layout writes directly under ``features/``). A worktree wires that
    directory in by symlink, so its absence and an empty one are different facts:

    ``readable``     the panel is on disk and can be scanned.
    ``awaiting``     ``features/`` is there and holds no ``financial.parquet`` yet,
                     so this case study has published no feature panel.
    ``unreachable``  ``features/`` itself is absent, so this checkout is not wired
                     to the case study and cannot report on it either way.
    """
    case_dir = get_case_study_dir(case_study_id)
    features_dir = case_dir / "features"
    panel_path = features_dir / "financial.parquet"
    if panel_path.exists():
        return "readable", panel_path
    if features_dir.exists():
        return "awaiting", panel_path
    return "unreachable", panel_path


def refuse_a_partial_view(unreachable: list[tuple[str, Path]], n_case_studies: int) -> None:
    # 中文说明
    # 如果当前检出看不到某个案例，就抛出异常，以区别于案例本身为空的情形。
    #
    # ML4T_OUTPUT_DIR 将每个案例重定向到临时根目录。pytest 会设置这个变量，这时目录为空完全正常。未设置时，各案例均接入正式存储，缺少 ``features/`` 反映的是当前检出无法访问，而非案例本身的状态。本笔记本报告的各项数字（数量、范围以及看似普遍出现的特征族前缀）都取决于能看到哪些案例。在只看到部分案例时发布这些数字，会在读者不知情的情况下用错分母。
    """Raise when a case study is invisible to this checkout rather than empty.

    ML4T_OUTPUT_DIR redirects every case study to a scratch root, which pytest sets and
    which legitimately holds nothing. Without it the case studies resolve to the canonical
    store, every one of them is wired in, and a missing ``features/`` is this checkout's
    limitation rather than the case study's state. Every number this notebook reports - the
    count, the range, and which family prefixes look universal - is taken over whichever
    case studies were visible, so publishing them under a partial view states the wrong
    denominator without saying so.
    """
    if not unreachable or os.environ.get("ML4T_OUTPUT_DIR"):
        return
    missing = "\n".join(
        f"  {DISPLAY_NAMES.get(cs, cs)}: no features/ at {display_path(path.parent)}"
        for cs, path in unreachable
    )
    raise RuntimeError(
        f"{len(unreachable)} of {n_case_studies} case studies are not wired into this "
        f"checkout, so their feature panels cannot be read and cannot be distinguished "
        f"from case studies that engineered none:\n{missing}\n"
        "Re-run from a checkout that links every case study's features/ directory."
    )


def load_feature_info(features_path: Path) -> dict:
    # 中文说明
    # 读取 financial.parquet 的表结构，载入特征汇总信息。
    """Load feature summary by introspecting financial.parquet schema."""
    schema = pl.scan_parquet(features_path).collect_schema()
    feature_names = [c for c in schema.names() if c not in _ID_COLS]
    n_features = len(feature_names)

    # 按名称前缀为特征分族，例如 "mom_"、"vol_"、"carry_"
    family_counts: dict[str, int] = {}
    for name in feature_names:
        parts = name.split("_")
        family = parts[0] if len(parts) > 1 else "other"
        family_counts[family] = family_counts.get(family, 0) + 1

    return {
        "n_features": n_features,
        "feature_names": feature_names,
        "family_counts": family_counts,
    }


# %%
# 载入所有特征信息
all_results: dict[str, dict] = {}
evaluated: dict[str, dict] = {}
awaiting: list[str] = []
unreachable: list[tuple[str, Path]] = []

for cs in CASE_STUDIES:
    state, panel_path = resolve_feature_panel(cs)
    if state == "readable":
        result = load_feature_info(panel_path)
        all_results[cs] = result
        evaluated[cs] = result
    elif state == "awaiting":
        awaiting.append(cs)
    else:
        unreachable.append((cs, panel_path))

refuse_a_partial_view(unreachable, len(CASE_STUDIES))

# 显示文字：已有特征的案例：`{len(evaluated)}`/`{len(CASE_STUDIES)}`
print(f"Case studies with features: {len(evaluated)}/{len(CASE_STUDIES)}")
if evaluated:
    print(f"  Available: {', '.join(DISPLAY_NAMES[cs] for cs in evaluated)}")
if awaiting:
    # 显示文字：等待生成特征的案例：`{', '.join((DISPLAY_NAMES.get(cs, cs) for cs in awaiting))}`
    print(f"  Awaiting features: {', '.join(DISPLAY_NAMES.get(cs, cs) for cs in awaiting)}")
if unreachable:
    # 显示文字：当前检出不可见的案例：`{', '.join((DISPLAY_NAMES.get(cs, cs) for (cs, _) in unreachable))}`
    print(
        "  Not visible in this checkout: "
        f"{', '.join(DISPLAY_NAMES.get(cs, cs) for cs, _ in unreachable)}"
    )

# %% [markdown]
# <a id="feature-inventory-summary"></a>
#
# ## 特征清单汇总
#
# 每个案例构造了多少特征，分属多少特征族？其中哪些族包含的特征最多？（通过多重检验校正的特征数由各案例上游的 `13_model_analysis.py` 生成；此处清点的是特征空间。）

# %%
if evaluated:
    summary_rows = []
    for cs, result in evaluated.items():
        summary_rows.append(
            {
                "case_study": DISPLAY_NAMES[cs],
                "n_features": result["n_features"],
                "n_families": len(result["family_counts"]),
                "top_families": ", ".join(
                    f"{k}({v})"
                    for k, v in sorted(result["family_counts"].items(), key=lambda x: -x[1])[:5]
                ),
            }
        )

    summary_df = pl.DataFrame(summary_rows)
    display(summary_df)
else:
    # 显示文字：暂无特征数据，请先运行各案例的特征工程笔记本。
    print("No feature data available yet. Run case study feature notebooks first.")

# %% [markdown]
# <a id="feature-count-comparison"></a>
#
# ## 比较特征数量
#
# 各案例的特征集规模有何不同？特征越多，可供研究的信号空间越丰富，但多重检验的负担也越重。

# %%
if evaluated:
    cs_names = [DISPLAY_NAMES[cs] for cs in evaluated]
    n_features = [evaluated[cs]["n_features"] for cs in evaluated]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cs_names,
            y=n_features,
            marker_color=COLORS["blue"],
            text=[str(n) for n in n_features],
            textposition="outside",
        )
    )
    # 显示文字：各案例构造的金融特征数
    # 显示文字：案例
    # 显示文字：特征数量
    fig.update_layout(
        title="Engineered financial features per case study",
        xaxis_title="Case study",
        yaxis_title="Number of features",
        height=450,
    )
    # 显示文字：在全部 `{len(CASE_STUDIES)}` 个案例中，已有数据的 `{len(n_features)}` 个案例的特征数从 `{min(n_features)}` 到 `{max(n_features)}` 不等
    print(
        f"feature counts range from {min(n_features)} to {max(n_features)} "
        f"across {len(n_features)} of {len(CASE_STUDIES)} case studies"
    )
    # 显示文字：柱形图横轴为案例，纵轴为各案例构造的金融特征数量，每根柱的上方标出了确切数量。各柱高度大体接近，期货案例最高，加密货币永续合约案例最低，其余案例介于两者之间。没有任何一个案例的特征空间远大于或远小于其他案例。
    show_plotly_with_alt(
        fig,
        (
            "A bar chart of the number of engineered financial features in each case "
            "study, with the case studies along the horizontal axis and the count on the "
            "vertical axis. Each bar is annotated with its exact count above it. The bars "
            "are of broadly similar height: the tallest belongs to the futures case study "
            "and the shortest to the crypto perpetuals one, with the rest clustered "
            "between them. No case study has a feature space dramatically larger or "
            "smaller than the others."
        ),
    )
else:
    # 显示文字：暂无特征数据。
    print("No feature data available.")

# %% [markdown]
# <a id="feature-family-distribution"></a>
#
# ## 特征族的分布
#
# 按特征名称的前缀把特征分为不同*特征族*，即取第一个下划线之前的词，例如 `mom_21` 和 `mom_63` 都计入 `mom`。这是一种粗略的机械分类方式。在九个差异很大的市场中可得到大约一百个前缀，但这会高估实际不同的构想数。有两类因素推高了数量。第一，每种资产类别确实有仅在其市场中出现的独特指标，例如期权的 `skew`/`term`/`iv`、市场微观结构的 `kyle`/`depth`、加密货币的 `funding`/`premium`，以及期货期限结构。第二，不一致的命名将一些共通概念拆开了，例如相同的布林带 %B 被写为 `bb` 和 `bollinger`，而 `r12`/`r36`/`past` 都表示不同窗口的动量。所以纵轴应理解为前缀清单，而非严格的分类体系。
#
# 这张图真正擅长展示的是跨资产规律。对于*反复出现*的前缀，热力图很容易看出分布，例如动量、波动率和收益几乎无处不在。上方热力图保留这些至少出现在两个案例中的前缀，覆盖最广的排在最上方。仅在单一市场出现的众多长尾前缀则汇总在配套柱形图中，统计每类资产贡献了多少个专有的指标前缀。

# %%
if evaluated:
    cs_list = list(evaluated)

    # 收集所有案例的特征族名称
    all_families: set[str] = set()
    for cs in cs_list:
        all_families.update(evaluated[cs]["family_counts"].keys())

    if all_families:
        # Breadth = number of case studies each family appears in; total count is
        # 广度表示某个特征族出现于多少案例。广度相同时按特征总数排序，让覆盖广、成员多的特征族排在热力图顶部。
        breadth = {
            fam: sum(1 for cs in cs_list if evaluated[cs]["family_counts"].get(fam, 0) > 0)
            for fam in all_families
        }
        total_count = {
            fam: sum(evaluated[cs]["family_counts"].get(fam, 0) for cs in cs_list)
            for fam in all_families
        }
        # 采用升序排序：Plotly 将第一个纵轴条目放在底部，因此覆盖最广、成员最多的特征族最终出现在顶部。
        recurring = sorted(
            (f for f in all_families if breadth[f] >= 2),
            key=lambda f: (breadth[f], total_count[f], f),
        )
        singletons = [f for f in all_families if breadth[f] == 1]

        # 资产专有的特征族恰好只出现于一个案例，统计这些特征族。
        singleton_counts = [
            sum(1 for f in singletons if evaluated[cs]["family_counts"].get(f, 0) > 0)
            for cs in cs_list
        ]

        heatmap_data = [
            [(evaluated[cs]["family_counts"].get(fam, 0) or float("nan")) for cs in cs_list]
            for fam in recurring
        ]

        # 兜底的“其他”组可能远大于有明确含义的特征族，使其他颜色难以区分。按第 90 百分位数截断色阶，使颜色梯度易读，打印的数量仍使用精确值。
        _flat = [v for row in heatmap_data for v in row if not np.isnan(v)]
        zmax_cap = float(np.nanpercentile(_flat, 90)) if _flat else None

        cs_labels = [DISPLAY_NAMES[cs] for cs in cs_list]
        fig = make_subplots(
            rows=2,
            cols=1,
            row_heights=[0.82, 0.18],
            vertical_spacing=0.09,
            subplot_titles=(
                f"{len(recurring)} prefixes recur across two or more asset classes",
                "Feature prefixes appearing in only one case study",
            ),
        )
        fig.add_trace(
            go.Heatmap(
                z=heatmap_data,
                x=cs_labels,
                y=recurring,
                colorscale=[[0.0, COLORS["silver_muted"]], [1.0, COLORS["blue"]]],
                zmax=zmax_cap,
                zmin=0,
                text=[
                    [f"{int(v)}" if not np.isnan(v) else "" for v in row] for row in heatmap_data
                ],
                texttemplate="%{text}",
                textfont={"size": 9},
                colorbar={"title": "Features", "len": 0.82, "y": 1.0, "yanchor": "top"},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=cs_labels,
                y=singleton_counts,
                marker_color=COLORS["amber"],
                text=singleton_counts,
                textposition="outside",
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        # 显示文字：特征前缀
        fig.update_yaxes(title_text="Feature prefix", row=1, col=1)
        # 显示文字：案例
        fig.update_xaxes(title_text="Case study", row=2, col=1)
        fig.update_yaxes(title_text="Specialized", row=2, col=1)
        # 明确标题层级：在顶部突出显示概括结论的主标题，两个子图的标签用较小字号和正文颜色。模板默认让子图标题更大且用蓝色，视觉层级会盖过主标题。
        fig.update_annotations(font={"size": 13, "color": COLORS["slate"]})
        fig.update_layout(
            title={
                "text": "Feature families by case study, ordered by how many share each",
                "font": {"size": 19},
            },
            height=max(500, len(recurring) * 26 + 280),
            width=max(700, len(cs_list) * 90 + 260),
        )
        # 显示文字：上下两幅子图共用底部的案例轴。上图以特征前缀为行、案例为列绘制热力图。有该前缀的单元格标出对应案例的特征数，数量越多颜色越深，没有的单元格留白，不标零。各行按前缀的覆盖广度排序，最多案例共有的前缀排在最上方。波动率、收益、动量、夏普比率和用于归入剩余特征的兜底前缀均覆盖多列。隐含波动率和方差溢价的前缀仅出现在涉及期权的两个案例中，接近底部的若干前缀仅出现于一两列。下图用琥珀色柱形统计各案例独有的前缀数，并标出数量。七个案例都拥有自己的专有前缀，股票 ETF 和期货案例最多。
        show_plotly_with_alt(
            fig,
            (
                "Two stacked panels sharing a case-study axis along the bottom. The upper panel "
                "is a heatmap of feature prefix against case study, one row per prefix, with "
                "each filled cell annotated by how many features that case study has under "
                "that prefix and shaded darker for larger counts; empty cells are blank rather "
                "than zero. Rows are ordered so the prefixes shared by the most case studies "
                "sit at the top: volatility, return, momentum, Sharpe and a residual catch "
                "prefix appear across several columns, while implied-volatility and "
                "variance-premium prefixes appear only in the two options-bearing case "
                "studies, and several prefixes near the bottom appear in one or two columns "
                "only. The lower panel is a bar chart in amber counting the prefixes that "
                "appear in one case study alone, annotated with its count; each of the "
                "seven has some, with the equity ETF and futures studies carrying the most."
            ),
        )
    else:
        # 显示文字：暂无特征族层面的数据。
        print("No family-level data available.")
else:
    # 显示文字：暂无特征数据。
    print("No feature data available.")

# %% [markdown]
# <a id="representative-features-across-case-studies"></a>
#
# ## 各案例的代表性特征
#
# 从每个案例的特征空间中，按表结构中的列顺序选取前几个名称，示例说明构造了哪些输入。这里展示的是清单，而非 IC 排名。每个特征的 IC 在各案例的评估笔记本中计算。

# %%
if evaluated:
    top_features_all = []
    for cs in evaluated:
        # 显示每个案例的前 5 个特征名称
        for feat_name in evaluated[cs]["feature_names"][:5]:
            top_features_all.append(
                {
                    "case_study": DISPLAY_NAMES[cs],
                    "feature": feat_name,
                }
            )

    if top_features_all:
        top_df = pl.DataFrame(top_features_all)
        display(top_df)
else:
    # 显示文字：暂无特征数据。
    print("No feature data available.")

# %% [markdown]
# <a id="breadth-vs-ic-the-fundamental-law-perspective"></a>
#
# ## 广度与 IC：主动管理基本定律的视角
#
# 主动管理基本定律表述如下：
#
# $$IR \approx IC \times \sqrt{BR}$$
#
# 其中 $BR$ 为独立投资决策的数量，粗略地可用可交易标的数量近似。下面的单元格用两种对照情况实际演算这一定律：一种是投资范围广但 IC 较小，另一种是范围窄、IC 却是前者的三倍。观察哪种情形的信息比率更高，以及高出多少。

# %%
# 实际计算正文描述的两个对照案例，让读者看到推导过程。
LAW_EXAMPLES = [
    ("wide universe, small IC", 0.01, 3000),
    ("narrow universe, larger IC", 0.03, 20),
]
# 显示文字：信息比率 IR = IC * sqrt(BR)
print("IR = IC * sqrt(BR)")
for _label, _ic, _br in LAW_EXAMPLES:
    print(f"  {_label:<28} IC {_ic:.2f}, BR {_br:>5,}  ->  IR {_ic * np.sqrt(_br):.2f}")

# %%
from case_studies.utils.analytics import DATASET_META, load_best_ic_per_family
from case_studies.utils.paired_metrics import _retired_prediction_hashes

if evaluated:
    # 这次调用漏传了 `exclude_prediction_hashes`。`load_best_ic_per_family` 的文档字符串说明，排除已退役的预测集是传入该参数的常见原因，而且“已退役的那一代预测，恰恰很可能就是覆盖率很高的那条记录”。函数依据全部候选记录中的最高覆盖率设定门槛，再对达到门槛的记录进行排名。因此，已被取代的一代预测如果在每个决策日都给出过评分，就能达到门槛，继而凭 IC 胜出。2026-09-18 实测，九个案例中有三个排在首位的是已退役的预测集：cme_futures（IC 为 0.0443，在用预测集为 0.0430）、fx_pairs（0.0150 对 0.0149）和 us_equities_panel。最后一个案例连报告的配置也变了：退役配置 gbm/leaves_63_huber 的 IC 为 0.0343，在用配置 gbm/leaves_63_mae 的 IC 为 0.0311。下方的信息比率估计以这些 IC 为输入，因此三个案例的估计值也都带有相应的偏差。（译注：原文末句写作“by the same amount”。上列三组数值是 IC，各组差值不同；本段未给出重新计算的信息比率，无法据此断定三个案例的信息比率偏差相等。）
    #
    # 按（训练运行、检查点）展开已退役的预测，而不直接采用记录的哈希值。原因是预测标识本身包含数据划分，而退役记录针对验证集。`populate_paired_metrics` 和 `20_strategy_synthesis/01_aggregate_synthesis` 都调用了辅助函数 `_retired_prediction_hashes`，因此这里与另两处从实现上就保持一致，无需人工逐项比对。
    _retired = frozenset().union(*(_retired_prediction_hashes(cs) for cs in CASE_STUDIES))
    # 显示文字：从 IC 比较中排除 `{len(_retired):,}` 个已退役的预测标识
    print(f"Excluding {len(_retired):,} retired prediction identities from the IC comparison")
    best_ic_df = load_best_ic_per_family(exclude_prediction_hashes=_retired)

    if not best_ic_df.is_empty():
        # 从所有模型族中取出每个案例的最高 IC
        best_per_cs = (
            best_ic_df.sort("ic_mean", descending=True, nulls_last=True)
            .group_by("case_study")
            .first()
            .select("case_study", "ic_mean")
        )

        breadth_data = []
        for row in best_per_cs.iter_rows(named=True):
            cs = row["case_study"]
            meta = DATASET_META.get(cs, {})
            n_entities = meta.get("entities", 0)
            ic = abs(row["ic_mean"]) if row["ic_mean"] is not None else 0.0
            if n_entities == 0 or ic == 0.0:
                continue
            ir_estimate = ic * np.sqrt(n_entities)
            breadth_data.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "universe_size": n_entities,
                    "best_abs_ic": round(ic, 4),
                    "estimated_ir": round(ir_estimate, 2),
                }
            )

        if breadth_data:
            breadth_df = pl.DataFrame(breadth_data).sort("estimated_ir", descending=True)
            display(breadth_df)
        else:
            # 显示文字：注册表中没有可用的 IC 数据。
            print("No IC data available from registry.")
    else:
        # 显示文字：注册表中暂时没有模型 IC 数据。
        print("No model IC data in registry yet.")
else:
    # 显示文字：暂无特征数据。
    print("No feature data available.")

# %%
# 绘制广度与 IC 的关系
if evaluated and "breadth_data" in dir() and breadth_data:
    # sizemode="area" is what makes the area proportional to the value. Plotly's default
    # 使用面积模式使圆的面积与数值成比例。Plotly 默认将 `size` 解释为直径，直接传入比率会使面积与比率的平方成比例，从而按平方关系夸大案例间的差距。
    MAX_MARKER_DIAMETER = 60
    _irs = [brow["estimated_ir"] for brow in breadth_data]
    _sizeref = 2.0 * max(_irs) / (MAX_MARKER_DIAMETER**2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[brow["universe_size"] for brow in breadth_data],
            y=[brow["best_abs_ic"] for brow in breadth_data],
            mode="markers+text",
            text=[brow["case_study"] for brow in breadth_data],
            textposition="top center",
            marker=dict(
                size=_irs,
                sizemode="area",
                sizeref=_sizeref,
                sizemin=4,
                color=COLORS["blue"],
                opacity=0.75,
                line=dict(width=1, color=COLORS["slate"]),
            ),
            showlegend=False,
        )
    )

    # 显示文字：最佳模型 |IC| 与可交易标的数量，标记面积表示估计信息比率
    # 显示文字：可交易标的数量（对数刻度）
    # 显示文字：最佳模型的 |IC|
    fig.update_layout(
        title="Best model |IC| against universe size, marker area by estimated IR",
        xaxis_title="Universe size (number of instruments, log scale)",
        yaxis_title="Best model |IC|",
        xaxis_type="log",
        height=450,
    )
    # 显示文字：散点图展示各案例最佳模型的信息系数绝对值与可交易标的数量之间的关系，横轴使用对数刻度，从大约二十个标的到数千个。每个带标签的标记代表一个案例，面积表示估计的信息比率，圆越大，比率越高。这些标记没有呈现一致的趋势。最高的信息系数来自约有一百个标的的案例，而覆盖面最大的几个案例中，有两个的信息系数分别处于中、低水平。标记面积与纵向位置讲述了不同的结果：最大的一批圆都在横轴右端，即交易范围最广的位置。
    show_plotly_with_alt(
        fig,
        (
            "A scatter plot of a case study's best model absolute information coefficient "
            "against the size of its instrument universe, with the horizontal axis on a "
            "logarithmic scale from about twenty instruments to several thousand. Each "
            "case study is one labelled marker whose area encodes its estimated "
            "information ratio, so a larger circle means a higher ratio. The markers do "
            "not line up along any trend: the highest coefficient belongs to a case study "
            "with about a hundred instruments, and two of the largest universes sit at "
            "middling and low coefficients. Marker area tells a different story from "
            "vertical position, with much the largest circles at the right-hand end of the "
            "axis, where the universes are widest."
        ),
    )

# %% [markdown]
# 图中两种视觉编码各有所指，应分开阅读。
#
# 纵向位置表示每次独立决策的信息系数，它没有随可交易标的数量增加而升高。图中最高的信息系数来自约一百个标的的案例，交易范围最广的案例里有两个都明显低于这个水平。因此，这里没有证据支持“标的越多，信号越好”。
#
# 标记面积表示估计的信息比率，最大的圆出现在横轴右端。这体现了本节开头的定律：信息比率等于信息系数乘以广度的平方根。因此，当可交易范围扩大一百倍时，即使信息系数缩小为十分之一，相乘后仍能得到相同的比率。覆盖范围较广的案例，即使单个信号较弱，仍可获得有竞争力的信息比率。
#
# 把这当作实证结果来读时，需要注意两点。首先，估计信息比率是把图中所示的信息系数代入公式计算得到，并非回测中实测的量，因此面积与位置之间的关系部分来自算术关系。其次，定律中的广度指的是*独立*的投资决策。即使投资范围涵盖三千只股票，如果它们同涨同跌，提供的独立决策也远少于三千。应用这一定律时，人们往往忽略的正是这一修正。

# %% [markdown]
# <a id="what-the-panels-above-show"></a>
#
# ## 上述图表展示了什么
#
# 本笔记本汇总各案例的 `data/features/financial.parquet` 和模型注册表中已有的数据。哪些特征族对哪些标签、哪些预测期限具有预测力，有多少个特征能通过 HAC 和 BH-FDR 校正，以及广度与 IC 大小如何相互作用，这些实质性结果来自每个案例自己的评估笔记本（各案例中的 `13_model_analysis.py`）。本汇总笔记本负责跨案例清点和展示，不自行计算 IC 或进行多重检验校正。
#
# **下一篇**：`09_model_based_features/case_study_temporal_summary` 从时序特征和基于模型的特征角度给出配套的汇总视图。
# **书中对应内容**：第 8.6 节讨论如何组合特征、控制搜索空间，避免数据挖掘偏差。
