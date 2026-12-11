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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="cross-case-study-temporal-feature-inventory"></a>
#
# # 九个案例研究的时间序列特征清单
#
# **第 9 章 | 第 9.7 节**
#
# **Docker 镜像**：`ml4t`
#
# 九个案例研究各自都设有一个基于模型的特征生成阶段，分别写出一个产物：`features/model_based.parquet`。本笔记本读取这些产物的**表结构（schema）**，把九个市场有哪些列、各列叫什么集中列在一起。
#
# 本篇的目的之一，就是讲清这项盘点的边界。列名不能证明拟合过哪种模型，列数也不能说明特征贡献。特征有没有预测价值，需要到各案例的建模阶段，根据留出折上的表现，对照结果登记库进行评估。这里的清单回答的是范围更小、同样值得问的问题：哪些市场生成了哪些类型的特征，命名是否符合本章的约定，以及哪些阶段根本没有产出文件。
#
# **学习目标**
#
# - 通过表结构查看特征生成阶段的输出，无需载入完整数据，并理解这种做法限制了哪些结论。
# - 对比九个市场中出现的模型特征类别，观察各市场自身的情况如何造成不均衡的覆盖。
# - 区分命名约定的检查与实际模型清单，理解在列名中匹配子串究竟能查到什么。
#
# **书中对应内容**
#
# 第 9 章第 9.7 节（总结）。
#
# **预备知识**
#
# 各案例基于模型的特征生成阶段须已运行，并写出 `features/model_based.parquet`。这一产物由流水线运行时生成，不随仓库分发，所以在刚检出的工作副本中运行本篇会得到空清单。这就是预期结果。下表会说明哪些案例的产物缺失，避免让读者以为这些特征并不存在。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 从产物的表结构读取各案例的时间序列特征清单。
"""Cross-case-study temporal feature inventory, read from artifact schemas."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import display

from utils.paths import get_case_study_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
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
SAMPLE_NAMES = 8

# %%
DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto perpetuals",
    "nasdaq100_microstructure": "Nasdaq-100 microstructure",
    "sp500_equity_option_analytics": "S&P 500 equity and options",
    "us_firm_characteristics": "US firm characteristics",
    "fx_pairs": "FX pairs",
    "cme_futures": "CME futures",
    "sp500_options": "S&P 500 options",
    "us_equities_panel": "US equities panel",
}

IDENTIFIER_COLUMNS = {
    "timestamp",
    "date",
    "symbol",
    "product",
    "asset",
    "stock_id",
    "instrument_id",
}

# 这里列出基于模型的特征应采用的名称标记，本章构建的每个特征类别各一个。如果列名含有某类别的标记，就把它计入该类。
FAMILY_TOKENS = {
    "garch": "conditional volatility",
    "hmm": "hidden Markov states",
    "regime": "regime indicators",
    "kalman": "filtered state",
    "arima": "autoregressive forecasts",
    "ffd": "fractional differencing",
    "spectral": "frequency decomposition",
    "bayesian": "posterior summaries",
    "har": "multi-horizon volatility",
    "hurst": "roughness",
}

# %% [markdown]
# <a id="reading-nine-schemas"></a>
#
# ## 读取九份表结构
#
# `pl.scan_parquet(...).collect_schema()` 仅读取文件尾部，就可以返回列名与类型，无需读取任何数据行。九个市场的产物可能达到数百万行；这种做法足以决定笔记本能否顺利打开，而做清单只需要这些信息。
#
# 所有计数都排除标识列。时间戳和交易标的是特征的索引；若把它们也计入，就会给每个案例平白多记两个它没有构建的特征。


# %%
def inventory_one(case_study: str) -> dict:
    # 中文说明
    # 列出一个案例模型特征文件的列名；若文件缺失，用一行记录缺失状态。
    """Column names of one case study's model-based artifact, or a row saying it is absent."""
    artifact = get_case_study_dir(case_study) / "features" / "model_based.parquet"
    if not artifact.exists():
        return {"case_study": case_study, "present": False, "columns": []}

    names = pl.scan_parquet(artifact).collect_schema().names()
    return {
        "case_study": case_study,
        "present": True,
        "columns": [name for name in names if name not in IDENTIFIER_COLUMNS],
    }


inventory = [inventory_one(case_study) for case_study in CASE_STUDIES]
present = [entry for entry in inventory if entry["present"]]
absent = [entry["case_study"] for entry in inventory if not entry["present"]]

# 显示文字：已生成模型特征文件的案例数：共 `{len(CASE_STUDIES)}` 个，其中 `{len(present)}` 个
print(f"Case studies with a model-based artifact: {len(present)} of {len(CASE_STUDIES)}")
if absent:
    print("Absent: " + ", ".join(DISPLAY_NAMES[case_study] for case_study in absent))
    # 显示文字：缺少产物只表明当前工作副本尚未运行该阶段。
    print("An absent artifact means that stage has not run in this checkout, nothing more.")

# %% [markdown]
# <a id="what-each-market-built"></a>
#
# ## 每个市场构建了什么
#
# 表格统计每个案例的列数，并根据列名中包含的标记，将每列归入相应的特征类别。解读表格时要注意这种归类的两个特点。
#
# 它做的是**命名检查**，无法检测模型本身。例如某案例可能拟合了隐马尔可夫模型，却将输出命名为 `state_probability`，表格就识别不出来。仍值得做这个检查，是因为命名约定原本就是为了让下游读者不用打开生成特征的笔记本，也能读懂每一列。该出现的标记缺失，意味着这项约定没有得到遵守。
#
# 同一列也可能**被重复计数**：若列名同时包含 `regime` 和 `hmm`，就会命中两个标记。因此，各类别计数相加不一定等于总列数。表中同时给出两者，以呈现差异，并未尝试将两个数字硬凑一致。

# %%
family_rows = []
for entry in present:
    columns = [name.lower() for name in entry["columns"]]
    row = {
        "case study": DISPLAY_NAMES[entry["case_study"]],
        "columns": len(columns),
        "columns matching no family": sum(
            1 for name in columns if not any(token in name for token in FAMILY_TOKENS)
        ),
    }
    for token in FAMILY_TOKENS:
        row[token] = sum(1 for name in columns if token in name)
    family_rows.append(row)

family_rows.sort(key=lambda row: row["columns"], reverse=True)

if family_rows:
    families = pl.DataFrame(family_rows)
    display(families)
    # 显示文字：至少出现在一个案例中的类别数：共 `{len(FAMILY_TOKENS)}` 类，其中 `{sum((1 for token in FAMILY_TOKENS if families[token].sum() > 0))}` 类出现
    print(
        f"Families present in at least one case study: {sum(1 for token in FAMILY_TOKENS if families[token].sum() > 0)} of {len(FAMILY_TOKENS)}"
    )
else:
    # 显示文字：没有可盘点的产物。请先运行各案例基于模型的特征生成阶段。
    print("No artifact to inventory. Run the case study model-based feature stages first.")

# %% [markdown]
# 值得重点看的是未命中任何类别标记的列数。数值大，可能意味着该市场确实使用了其他模型特征，也可能是某一类别实际存在、却取了不同的名字。单凭表格分不出是哪一种，文末的列名样本可用来核实：若只是本章使用全称而案例用了缩写，属于后者；若是陌生的量，可能属于前者。

# %%
if family_rows:
    figure = go.Figure(
        go.Bar(
            x=[row["case study"] for row in family_rows],
            y=[row["columns"] for row in family_rows],
            marker_color=COLORS["blue"],
            text=[str(row["columns"]) for row in family_rows],
            textposition="outside",
        )
    )
    # 显示文字：各市场基于模型的特征列数，按文件表结构统计
    figure.update_layout(
        title="Model-based columns per market, counted from the schema",
        yaxis_title="Columns",
        xaxis_tickangle=-40,
    )
    # 显示文字：条形图显示各案例产出的模型特征列数，按数量从多到少排列，每个条形上方标注具体数值。
    show_plotly_with_alt(
        figure,
        "A bar chart of the number of model-based feature columns each case study produced, "
        "ordered from most to fewest, with the count printed above each bar.",
    )

# %% [markdown]
# <a id="the-same-counts-by-family"></a>
#
# ## 将同一组计数按类别拆开
#
# 分组图画出命名约定的覆盖情况：在九个市场中，有多少市场的列名包含相应类别的标记。它描绘了实际生成的列及其命名，却不能支持两种容易冒出的结论。某类仅出现在一个市场，不能据此断定它专用于该资产；其他市场可能使用了不同名称，也可能仅因案例范围而未构建，与适用性无关。某类到处出现，也不能说明它具有普适性；本篇并未检验它在任何一个市场有无预测能力。

# %%
if family_rows:
    # ml4t_palette 的可用颜色数上限是调色板自身长度，因此采用循环取色，而不直接按序号索引。
    palette = ml4t_palette(len(family_rows), categorical=True)
    figure = go.Figure()
    for position, row in enumerate(family_rows):
        color = palette[position % len(palette)]
        figure.add_trace(
            go.Bar(
                name=row["case study"],
                x=list(FAMILY_TOKENS),
                y=[row[token] for token in FAMILY_TOKENS],
                marker_color=color,
            )
        )
    # 显示文字：各市场覆盖了哪些基于模型的特征类别
    figure.update_layout(
        title="Which families of model-based feature reached which market",
        yaxis_title="Columns",
        barmode="group",
        xaxis_tickangle=-40,
    )
    # 显示文字：分组条形图中，每组代表一个模型类别，组内每根条代表一个案例，显示各市场为相应类别贡献了多少列。多数组只有少数市场出现，而非覆盖全部市场；bayesian、har 和 hurst 这三类完全没有条形。
    show_plotly_with_alt(
        figure,
        "A grouped bar chart with one group per model family and one bar per case study inside "
        "it, showing how many columns each market contributed to each family. Most groups are "
        "occupied by a few markets rather than all of them, and three families - bayesian, "
        "har and hurst - carry no bars at all.",
    )

# %% [markdown]
# <a id="a-sample-of-the-names-themselves"></a>
#
# ## 直接抽查列名
#
# 上面的计数看不见具体列名，这里正好核查未匹配项。每行列出一个列名及其命中的类别。若一类都未命中，可能是标记表没有收录某个缩写，也可能确实属于十类以外的量。样本按各文件的表结构顺序取前 `SAMPLE_NAMES` 列，也就是生成阶段写入的顺序，大致对应原笔记本构造特征的顺序。
#
# 一个自然的下一步是把表中发现的缩写加到 `FAMILY_TOKENS` 里，但也须谨慎。若不断扩充标记表，直到不剩任何未匹配列，它就会沦为对现有名称的记载，失去检查命名约定的作用。

# %%
if present:
    display(
        pl.DataFrame(
            [
                {
                    "case study": DISPLAY_NAMES[entry["case_study"]],
                    "column": name,
                    "families its name matches": ", ".join(
                        token for token in FAMILY_TOKENS if token in name.lower()
                    )
                    or "none",
                }
                for entry in present
                for name in entry["columns"][:SAMPLE_NAMES]
            ]
        )
    )

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 本篇要点
#
# 1. **读取表结构适合盘点，不能据此断言特征有效。** 读取九个 Parquet 文件尾部，开销极小，就能知道有哪些列。但要衡量某一列有多少价值，还要看各案例建模阶段在结果登记库中的对比。
# 2. **在列名中匹配子串，检验的是命名约定。** 它能找到按类别命名的列，也会漏掉未按约定命名的列。因此，表中某处为零，既可能代表该类别缺失，也可能只是它采用了别的名字。应查看名称样本逐项判断。如果把标记列表扩大到每一列都能匹配，就等于取消了检查，而非通过了检查。
# 3. **覆盖不均反映实际生成的特征和使用的名称，不能说明技术适不适合该市场。** 在某个市场的表结构中没有找到一个类别，可能是确实没做、命名不同，或不在案例范围内。仅凭表结构无法区分；判断技术的市场适用性，需要该案例自己的评估结果。
# 4. **文件缺失反映的是当前工作副本的情况。** 这些文件由流水线生成，不提交到仓库；在这里看到空清单，意味着相关阶段尚未运行。本笔记本专门安排了缺失提示，以免把它误读成没有特征。
#
# **下一章**：第 10 章把相同原则应用于文本特征。此时要拟合的
# 对象是嵌入模型，决定特征是否可用的约束是该模型在何时完成训练。
