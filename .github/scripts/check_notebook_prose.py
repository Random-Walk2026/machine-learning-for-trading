#!/usr/bin/env python3
# 中文说明
# 图的标题、描述和正文都必须与单元格实际绘制的图一致。
#
# 看不到图的读者通过替代文本了解图的内容。如果替代文本提到的图表根本没有画出来，
# 那么与看得见图的读者相比，他们得到的岂止是更少的信息，
# 还是错误的信息。仓库里原有的工具都发现不了这种错误：ruff、格式化工具和
# 笔记本测试检查的都是代码，而把正文中的“热力图”改成“分组条形图”，
# 一行代码也不用改。
#
# 检查会报告以下四类情况：
#
# - 图标题通过插值嵌入计算结果，或长度超过 75 个字符（A9）
# - 替代文本提到的图表类型与单元格实际绘制的不符
# - Matplotlib 只调用一次条形绘图函数、只绘制一个数据系列，文字却称条形按组排列
# - 把水平条形的长度称为高度
# - 生成正文时直接对序列做聚合，而没有读取笔记本已绑定的值（A11）
#
# A11 对照 `.github/ci/figure-prose-recomputed.txt` 进行检查，该文件列出目前存在这类问题的位置。
# 修复时要在 `display()` 之前将结果绑定到变量，这会改动代码单元格，需要重新执行笔记本。
# 因此先列出现有问题，暂不修复，清单只能缩短：发现清单之外的问题会使检查失败，
# 清单里的问题已经消失但条目仍在，也会使检查失败。
#
# 有必要说明这条规则不做哪些判断，因为它的适用范围经过有意限定和实际检验。
# `nasdaq100_microstructure/05_evaluation` 把一幅有二十个条形的 `go.Bar` 图称为“直方图”，
# 还说同族配对与跨族配对“分开绘制”，但单元格既没有分箱，也没有分开绘制。
# 这段描述随笔记本一起发布，后来是人工阅读才发现了问题。这条规则有意不报告这种情况：
# 离散直方图确实可以用条形绘图函数绘制，因此仅凭条形绘图调用无法否定“直方图”的说法，
# 至于是否分开绘制这一更具体的说法，更是无法仅凭这次调用判断。若规则把它报出来，
# 仓库里所有描述正确的离散直方图都会一并被报出来。这一条款中需要人工阅读的部分
# 应列入每份笔记本的审阅清单，本文件负责机器能够判定的部分。
#
# 只有图表类型的检查仅限于替代文本。图前后的 Markdown 经常提到其他图，又不带指示词。
# 如果把这些话当作对相邻单元格的描述，每个案例研究都会产生一次误报。替代文本则天然只描述一幅图。
# 分组和高度规则对替代文本和正文都适用，因为分组与高度描述的是图的结构，
# 并不指称图表类型，而且已经发布的那一处高度错误就在正文中。
#
# **本文件是这条规则的权威版本。** agents 仓库的 `scripts/check_notebook_prose.py` 在更全面的正文检查中，
# 将同样的三项检查列为 A10 条款。其余规则不适合在这里用作合并门槛：
# 在本仓库的 `0c4b8253` 版本上实测，全套检查在 212 份笔记本中报告了 1,237 处违规，
# 其中 603 处都来自同一条有关代码单元格内注释块的规则。接入全套检查会让所有尚未合并的 PR
# 都检查失败，等于下令停工。单独运行 A10 时，违规数为零。两份实现用相同的用例约束行为，
# 本仓库使用 `--selftest`，另一仓库使用 `tests/test_notebook_prose_checks.py`。
# 因此，修改任一实现时，本仓库或另一仓库各自的测试都能发现行为变化；如果只在一边新增用例，
# 测试则发现不了两边的差异。这是保留两份实现时接受的局限。
#
# 仅使用标准库，不导入或执行被检查的代码。`--selftest` 验证每条规则在该触发时会触发，
# 在不该触发时不会触发。
"""A figure's title, description and prose must all describe the figure the cell draws.

A reader who cannot see a figure is handed its alt text instead. When that text names a
chart the cell never draws, that reader is not told less than a sighted one, they are
told something false, and nothing in the repository could see it: ruff, the formatter and
the notebook tests all read code, and a prose rewrite that swaps "heatmap" for "grouped
bars" changes no code at all.

Four shapes are reported:

- a figure title that interpolates a computed result, or runs past 75 characters (A9)
- alt text naming a chart type the cell does not draw
- bars described in groups where one Matplotlib bar call draws one series
- a horizontal bar's extent called its height
- generated prose that aggregates a series instead of reading a value the notebook bound (A11)

A11 runs against `.github/ci/figure-prose-recomputed.txt`, which lists the sites that exist
today. The fix binds a name before the `display()`, which is a code-cell change and costs a
re-execution, so the sites are listed rather than fixed and the list may only shrink: an
unlisted site fails, and so does a listed one that is no longer there.

What it does NOT decide is worth stating, because the boundary is deliberate and was
measured. `nasdaq100_microstructure/05_evaluation` called a twenty-bar `go.Bar` chart "a
histogram" whose within-family and cross-family pairs were "drawn separately", and the
cell neither bins nor separates. That shipped, and was found by reading rather than by
this rule, which stays silent on it on purpose: a discrete histogram IS drawn with bar
calls, so a bar call cannot refute the word "histogram", and the narrower claim about
separation is not decidable from the call at all. A rule that reported it would report
every honest discrete histogram in the repository with it. The reading half of the clause
belongs in the per-notebook review checklist; this file is the half a machine can settle.

Only chart-type claims are restricted to alt text. Markdown around a figure names other
figures constantly and without a deictic, so reading it as a claim about the cell beside
it reports a false positive per case study; alt text has one subject by construction. The
grouping and height rules apply to both, because both describe a structure rather than
name a chart, and the one shipped height error was in prose.

**This file is canonical for this rule.** `scripts/check_notebook_prose.py` in the agents
repository carries the same three checks as clause A10 of its larger prose sweep, whose
other rules are not gateable here: measured over this repository at `0c4b8253`, the whole
sweep reports 1,237 violations across 212 notebooks, 603 of them a single rule about
comment blocks inside code cells. Wiring that would red every open PR, which is a
stop-work order rather than a gate. A10 alone reports zero. Both copies are pinned by the
same cases - `--selftest` here, `tests/test_notebook_prose_checks.py` there - so an edit
to either is caught by its own tests; a case added to one side only is not, and that is
the accepted limit of keeping two copies.

Stdlib only, nothing imported or executed. `--selftest` proves each rule fires and does
not fire.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

UNRESOLVED = object()


# A9. 图标题。标题以粗体显示在坐标轴上方，过长就会换行，占用绘图区。
# 若标题写入计算结果，读者就得重新看图才能核实。标题说明图中展示的内容，
# 数值留在坐标轴、图例和输出中，对结果的解读则写在图前后的 Markdown 中
# （2026-09-09 定）。
#
# 规则见 `.claude/skills/notebook-figures/SKILL.md`，由两处检查共同执行：
# `check_notebook_conformance.py` 的 `fig-titles` 检查标题*字面量*中的数值，
# 这里的 A9 检查插值和 75 个字符的长度上限。A9 以前只检查
# `add_message_title`，因此从未检查 Plotly 的 `update_layout(title=...)` 和 Matplotlib 的 `set_title`，
# 而书中几乎每幅图都用了这两种方式之一。匹配时遍历抽象语法树，不用正则表达式，
# 因为 `update_layout` 的标题经常由跨行字符串隐式拼接而成，
# `title=dict(text=...)` 也有嵌套结构。
TITLE_MAX_CHARS = 75
# Plotly 没有 `subtitle=` 参数，本项目惯用的写法是在标题字符串内用 `<br><sub>…</sub>` 添加副标题，
# 因此长度上限只适用于主标题。这与 `add_message_title` 的处理方式相同：限制第一个参数的长度，
# 不限制 `subtitle=`。
TITLE_SUBTITLE_SPLIT = re.compile(r"<br\s*/?>", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
# 用于显示数值的格式说明符可通过输出类型或数位分组符识别。
# 先检查日期时间格式，因为 `%Y-%m-%d` 以 `d` 结尾，
# 否则会被误判为整数类型。
DATETIME_SPEC = re.compile(r"%[a-zA-Z]")
NUMERIC_SPEC = re.compile(r"[bdeEfFgGnoxX%]$|[,_]")
# 这里列出无论作用于什么对象都返回数值的调用和属性。有意排除了 `min`、`max`、
# `median` 和 `quantile`，因为它们在选取值时保留原类型。例如，
# `options["timestamp"].max()` 得到的是日期。把这些调用一概视为数值计算，曾误报
# `02_financial_data_universe/07_sp500_options_eda` 中五个合规的“截至 {sample_date}”标题。
# 真正的数值结果带有格式说明符，检查时会先看说明符。
NUMERIC_CALLS = frozenset(
    [
        "len",
        "sum",
        "round",
        "abs",
        "float",
        "int",
        "mean",
        "std",
        "var",
        "corr",
        "corrcoef",
        "count",
        "nunique",
        "cumsum",
        "prod",
        "sqrt",
        "log",
        "log10",
        "exp",
        "dot",
        "norm",
        "rank",
    ]
)
NUMERIC_ATTRS = frozenset({"height", "size", "shape", "ndim"})

# A11. 生成正文时必须读取笔记本已绑定的值，不能在 f 字符串里对序列做聚合。
# `rules/notebook-standards.md` 要求显示的每个数都等于刚刚计算出的数。
# 如果在插值时做聚合，得到的就是 f 字符串自身生成的数，
# 因此检查字符串是否包含该数必然会通过。
#
# 判断这究竟是缺陷，还是仅仅为了方便排版，要看这个值在别处是否也存在。
# `f"{sharpe:.2f}"` 引用一个已有的值，可以用它绘图、制表，也可以用断言核验。
# `f"{returns.mean():.2f}"` 则生成一个笔记本其他地方都没有保存的统计量，
# 因而无法用下方的句子核对上方的图。修改图本身的计算时，图会随之变化，
# 句子里的数却不会变。只要先把结果绑定到变量，就能修复。
#
# 这里只列聚合操作。有意排除了算术运算：`impact * 10000` 和图中展示的是同一个量，
# 只是改用基点表示。出于同样的原因，也排除了 `len()`：对绘图所用的列表计数，
# 结果不会与图不符。
AGGREGATING = frozenset(
    {
        "mean",
        "std",
        "var",
        "sum",
        "quantile",
        "median",
        "corr",
        "corrcoef",
        "prod",
        "cumsum",
        "cumprod",
        "skew",
        "kurt",
        "mode",
        "value_counts",
        "describe",
        "min",
        "max",
    }
)
# `min` 和 `max` 可以做聚合，但同样的写法也用于两种不应算作聚合结果的情况。
# `max(abs(x), 1e-08)` 通过设置下限防止除以零：传入两个位置参数时，是从两个标量中选一个，
# 并没有对序列做归约，因此不存在可能与句子上方的图不一致的序列。
# 此外，最早或最晚的时间戳表示数据覆盖的边界，并非基于数据计算的结果。
# “覆盖 2019-01-02 至 2024-12-31”描述的是一个日期范围。
#
# 这两种情况都不能凭名称判断。名为 `max_dd_date` 的列也可能存放浮点数，
# 仅看源码无法确定类型，因此按子串匹配会让统计量仅凭名称获得豁免。
# 格式说明符可以区分类型：`%Y-%m-%d` 不能用于浮点数，`.2f` 不能用于日期时间值。
# 在本仓库实测，检查格式说明符后，34 个日期范围中只有 4 个仍被报告，
# 因为它们完全没有格式说明符；对所有调用一律报告的规则则报出了
# 32 个日期范围。
EXTREMA = frozenset({"min", "max"})
DATE_FORMAT = re.compile(r"%[aAbBcdHIjmMpSUwWxXyYZ]")

ARITHMETIC = (ast.Div, ast.Mult, ast.Sub, ast.Pow, ast.Mod, ast.FloorDiv)


def markdown_cells(src: str):
    # 中文说明
    # 对每个 jupytext 百分号格式的 Markdown 单元格，逐一产出 (line_offset, text, tagged_results)。
    """Yield (line_offset, text, tagged_results) for each jupytext percent markdown cell."""
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("# %% [markdown]"):
            tagged = "results" in lines[i]
            start = i + 2
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("# %%"):
                line = lines[i]
                body.append(line[2:] if line.startswith("# ") else "")
                i += 1
            yield start, "\n".join(body), tagged
        else:
            i += 1


def code_cells(src: str):
    # 中文说明
    # 对每个 jupytext 百分号格式的代码单元格，逐一产出 (line_offset, [lines], tagged_results)。
    #
    # 第一个 `# %%` 上方的 YAML 文件头不属于单元格，直接跳过。
    """Yield (line_offset, [lines], tagged_results) for each jupytext percent code cell.

    The YAML front matter above the first `# %%` is not a cell and is skipped.
    """
    lines = src.splitlines()
    i = 0
    while i < len(lines) and not lines[i].startswith("# %%"):
        i += 1
    while i < len(lines):
        if lines[i].startswith("# %%") and "[markdown]" not in lines[i]:
            tagged = "results" in lines[i]
            start = i + 2
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("# %%"):
                body.append(lines[i])
                i += 1
            yield start, body, tagged
        else:
            i += 1


def dedent_cell(body: list[str]) -> str:
    # 中文说明
    # 将单元格的各行作为可解析的源码返回。单元格不会从代码块中间开始，因此可以原样保留。
    """A cell's lines as parseable source. A cell never opens mid-block, so this is verbatim."""
    return "\n".join(body)


def _cell_literals(tree: ast.AST) -> dict[str, ast.expr]:
    # 中文说明
    # 在本单元格中只绑定一次，且所绑定内容的文本可以确定的名称。
    #
    # 如果某个名称被赋值两次，或在单元格的任何位置被赋予其他内容，就将它排除：
    # 继续追踪这个名称会报告与读者实际看到的内容不符的文本。
    """Names bound exactly once in this cell to something whose text is knowable.

    A name assigned twice, or assigned anything else anywhere in the cell, is dropped:
    following it would report text that is not what reaches the reader.
    """
    bound: dict[str, ast.expr] = {}
    spoiled: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AugAssign):
            target, value = node.target, None
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        if target.id in bound or value is None:
            spoiled.add(target.id)
        else:
            bound[target.id] = value
    return {name: value for name, value in bound.items() if name not in spoiled}


def _literal_text(node: ast.expr, names: dict[str, ast.expr] | None = None) -> str | object:
    # 中文说明
    # 字符串在源码中的字面文本，略去插值部分。
    #
    # 如果无法直接从源码读出文本，则返回 ``UNRESOLVED``。可以解析字符串拼接、
    # 对字面量片段使用的 ``str.join``、两个分支都是字面量的条件表达式，
    # 以及在同一单元格中只绑定一次的名称。
    """The source-literal text of a string, interpolations blanked out.

    ``UNRESOLVED`` where the text cannot be read off the source. Concatenation,
    ``str.join`` over literal parts, a conditional whose branches are both literal, and a
    name bound once in the same cell all resolve.
    """
    names = names or {}
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else UNRESOLVED
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_text(node.left, names)
        right = _literal_text(node.right, names)
        if left is UNRESOLVED or right is UNRESOLVED:
            return UNRESOLVED
        return f"{left}{right}"
    if isinstance(node, ast.IfExp):
        # 不同次运行中，读者可能看到不同分支的内容。把两者拼接起来检查，
        # 就能让每个分支都接受规则检查，无须判断实际执行哪一个。
        body = _literal_text(node.body, names)
        orelse = _literal_text(node.orelse, names)
        if body is UNRESOLVED or orelse is UNRESOLVED:
            return UNRESOLVED
        return f"{body}\n{orelse}"
    if isinstance(node, ast.Name) and node.id in names:
        return _literal_text(names[node.id], names)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.List | ast.Tuple)
    ):
        separator = _literal_text(node.func.value, names)
        parts = [_literal_text(part, names) for part in node.args[0].elts]
        if separator is UNRESOLVED or any(part is UNRESOLVED for part in parts):
            return UNRESOLVED
        return str(separator).join(str(part) for part in parts)
    return UNRESOLVED


DRAWING_CALLS: dict[str, frozenset[str]] = {
    "bar": frozenset({"bar", "bar_vertical", "histogram"}),
    "barh": frozenset({"bar", "bar_horizontal", "histogram"}),
    "Bar": frozenset({"bar", "bar_vertical", "bar_horizontal", "histogram"}),
    "hist": frozenset({"histogram", "bar", "bar_vertical"}),
    "hist2d": frozenset({"histogram", "heatmap"}),
    "Histogram": frozenset({"histogram", "bar"}),
    "plot": frozenset({"line"}),
    "step": frozenset({"line"}),
    "stackplot": frozenset({"line", "area"}),
    "line": frozenset({"line"}),
    "fill_between": frozenset({"area", "line"}),
    "fill_betweenx": frozenset({"area", "line"}),
    "scatter": frozenset({"scatter"}),
    "Scatter": frozenset({"line", "scatter"}),
    "Scattergl": frozenset({"line", "scatter"}),
    "errorbar": frozenset({"line", "scatter"}),
    "hexbin": frozenset({"scatter", "heatmap"}),
    "imshow": frozenset({"heatmap"}),
    "matshow": frozenset({"heatmap"}),
    "pcolormesh": frozenset({"heatmap"}),
    "pcolor": frozenset({"heatmap"}),
    "Heatmap": frozenset({"heatmap"}),
    "contour": frozenset({"contour"}),
    "contourf": frozenset({"contour"}),
    "pie": frozenset({"pie"}),
    "Pie": frozenset({"pie"}),
    "boxplot": frozenset({"box"}),
    "Box": frozenset({"box"}),
    "bxp": frozenset({"box"}),
    "violinplot": frozenset({"violin"}),
    "Violin": frozenset({"violin"}),
    # Plotly Express 和 seaborn 使用各自的函数名绘制相同类型的图表，`fig.add_*`
    # 则是 Plotly 使用上述数据轨迹构造函数的简写。这里漏掉函数名，检查器就会把相应单元格
    # 当作什么图都没画。因此，`px.histogram` 和 `sns.histplot` 都曾导致
    # 正确的替代文本被误报。
    "histogram": frozenset({"histogram", "bar"}),
    "histplot": frozenset({"histogram", "bar"}),
    "displot": frozenset({"histogram", "bar"}),
    "countplot": frozenset({"bar"}),
    "barplot": frozenset({"bar"}),
    "lineplot": frozenset({"line"}),
    "kdeplot": frozenset({"line"}),
    "ecdfplot": frozenset({"line"}),
    "stairs": frozenset({"line"}),
    "area": frozenset({"area", "line"}),
    "scatterplot": frozenset({"scatter"}),
    "stripplot": frozenset({"scatter"}),
    "swarmplot": frozenset({"scatter"}),
    "regplot": frozenset({"scatter", "line"}),
    "lmplot": frozenset({"scatter", "line"}),
    "jointplot": frozenset({"scatter"}),
    "eventplot": frozenset({"scatter"}),
    "heatmap": frozenset({"heatmap"}),
    "density_heatmap": frozenset({"heatmap"}),
    "pcolorfast": frozenset({"heatmap"}),
    "boxenplot": frozenset({"box"}),
    "broken_barh": frozenset({"bar", "bar_horizontal"}),
    "add_bar": frozenset({"bar", "bar_vertical", "bar_horizontal"}),
    "add_scatter": frozenset({"line", "scatter"}),
    "add_heatmap": frozenset({"heatmap"}),
    "add_histogram": frozenset({"histogram", "bar"}),
    "add_box": frozenset({"box"}),
    "add_violin": frozenset({"violin"}),
    "add_pie": frozenset({"pie"}),
}
BAR_CALLS = frozenset(
    {
        "bar",
        "barh",
        "Bar",
        "hist",
        "Histogram",
        "histogram",
        "histplot",
        "barplot",
        "countplot",
        "add_bar",
        "add_histogram",
    }
)

# 每一项列出描述图表结构的短语，以及单元格相应地必须绘制的图表类型。只收录含义明确的短语：
# 单独的“scatter”既可指散点图，也同样常用作动词；“curve”（曲线）会出现在“equity curve”（净值曲线）中，
# “bars”（条形）也会出现在“error bars”（误差棒）和“colour bar”（色条）这类说法中。
# 因此，下面要么匹配表意明确的完整短语，要么排除相应用法。
LAYOUT_CLAIMS: list[tuple[str, str]] = [
    (r"(?<!error[- ])(?<!colour[- ])(?<!color[- ])(?<!tool)\bbar chart\b", "bar"),
    (r"\bgrouped bars?\b|\bclustered bars?\b|\bgroups? of bars\b", "bar"),
    (r"\bheat ?maps?\b", "heatmap"),
    (r"\bscatter ?plots?\b|\bscatter chart\b|\bscatter of\b", "scatter"),
    (r"\bhistograms?\b", "histogram"),
    (r"\bpie chart\b", "pie"),
    (r"\bbox ?plots?\b", "box"),
    (r"\bviolin plots?\b", "violin"),
    (r"\bline charts?\b|\bline plots?\b", "line"),
    (r"\bstacked areas?\b|\barea chart\b", "area"),
    (r"\bcontour (?:plot|lines)\b", "contour"),
]
LAYOUT_CLAIMS_COMPILED = [(re.compile(p, re.I), kind) for p, kind in LAYOUT_CLAIMS]
# “用一条竖线标记中位数”和“每份合约对应一个水平条形”都没有断言图表是条形图：
# 前者是 `ax.scatter(marker="|")`，后者是用一条较粗的 `go.Scatter` 线画出的甘特图条形，
# 两者都准确描述了读者看到的图形。因此，仅凭方向无法做检查。语料中五个与方向有关的报告里，
# 有三个其实准确描述了图形标记。可检查的只有上面列出的图表类型，
# 以及 `barh` 的高度规则，后者仅在确实调用了
# `barh` 绘图时才会触发。

# 要说条形按组排列，同一坐标轴上就得有多个条形数据系列。如果数据框已经汇总到每个类别一行，
# 一次 `ax.barh` 调用就只会为每个类别画一个条形，
# 这个坐标轴上根本没有文字所说的组内比较。
GROUPING_CLAIM = re.compile(
    r"\bgrouped bars?\b|\bclustered bars?\b|\bgroups? of bars\b|\bwithin (?:a|each) group\b",
    re.I,
)
# `barh` 绘制的条形以长度表示数值，不能称为高度。区分这两个词并非咬文嚼字：
# 用错词说明这句话原本描述的是另一幅图。
HEIGHT_CLAIM = re.compile(r"\bheights?\b", re.I)

# 指向另一幅图的句子并未描述当前这幅图。对于绘制 `barh` 图的单元格，写“下方的热力图
# 列出了每个案例研究中各配置方法的结果”完全正确。如果检查器硬把这句话当成对当前坐标轴的描述，
# 就会让人觉得只能豁免这条检查。因此要逐句匹配描述；只要一句话含有下列指向别处的词之一，
# 就不把它当作对当前单元格所绘图形的描述。
ELSEWHERE = re.compile(
    r"\b(?:below|above|earlier|later|next|previous|preceding|following|elsewhere)\b", re.I
)
SENTENCE_SPLIT = re.compile(r"(?<=[.;:!?])\s+|\n{2,}")


def _claim_sentences(text: str) -> list[str]:
    # 中文说明
    # *text* 中描述当前图的句子。
    """The sentences of *text* that are about the figure at hand."""
    return [s for s in SENTENCE_SPLIT.split(text) if s and not ELSEWHERE.search(s)]


def _is_matplotlib_bar(node: ast.Call) -> bool:
    # 中文说明
    # 如果 `bar`/`barh` 来自 Matplotlib，则返回 True，因为仅凭函数名就能确定条形方向。
    """True where `bar`/`barh` is Matplotlib's, whose name alone fixes the orientation."""
    if any(kw.arg == "orientation" for kw in node.keywords):
        return False
    receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
    while isinstance(receiver, (ast.Attribute, ast.Subscript, ast.Call)):
        receiver = getattr(receiver, "value", None) or getattr(receiver, "func", None)
    return not (isinstance(receiver, ast.Name) and receiver.id in ("px", "go", "plotly", "pl"))


def _drawn_kinds(tree: ast.AST) -> tuple[set[str], set[str], int, bool]:
    # 中文说明
    # `(所绘图表类型, 绘图调用名称, 条形图类调用次数, 是否有条形图调用位于循环内)`。
    """`(kinds drawn, drawing call names, bar-family call count, a bar call sits in a loop)`."""
    kinds: set[str] = set()
    names: set[str] = set()
    bars = 0
    looped = False
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While, ast.comprehension))]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in DRAWING_CALLS:
            continue
        given = DRAWING_CALLS[name]
        if name in ("bar", "barh") and not _is_matplotlib_bar(node):
            given = frozenset({"bar", "bar_vertical", "bar_horizontal"})
        kinds |= given
        names.add(name)
        if name in BAR_CALLS:
            bars += 1
            # 如果条形图函数本身就能分组，调用一次并不能证明只有一个数据系列：
            # `px.bar(..., color=..., barmode="group")` 和 `sns.barplot(..., hue=...)` 都能
            # 一次画出分组条形图，`bottom=`/`left=` 则可用于堆叠条形。只有单独调用一次
            # Matplotlib 的 `ax.bar`/`ax.barh`，不加这些设置，才表示“一个数据系列”。
            # `color=` 在 Plotly Express 和 seaborn 中用于分组，在 Matplotlib 中则是逐个条形指定颜色的列表，
            # 不起分组作用；Matplotlib 通过 `bottom=`/`left=` 实现堆叠。
            stacked = {kw.arg for kw in node.keywords} & {"bottom", "left"}
            if (
                not _is_matplotlib_bar(node)
                or stacked
                or any(node in ast.walk(loop) for loop in loops)
            ):
                looped = True
    return kinds, names, bars, looped


# 一幅图不一定在一个单元格里画完。每个案例研究的阶段 05 评估笔记本都采用相同的写法：
# 在一个单元格中调用 `make_subplots`，在接下来的三个单元格中调用 `fig.add_trace`，
# 最后调用 `show_plotly_with_alt`。如果只读含替代文本的单元格，就会误报替代文本提到了条形，
# 却找不到相应绘图调用，而条形其实是在往前数两个单元格的地方画的。因此要沿相邻的
# 代码单元格往回逐个收集图表类型，直到创建图的那个单元格，
# 并将它也算在内。
FIGURE_CONSTRUCTORS = frozenset({"subplots", "subplot_mosaic", "figure", "Figure", "make_subplots"})
MAX_CELLS_BACK = 8


def _constructs_a_figure(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in FIGURE_CONSTRUCTORS:
                return True
    return False


def _alt_strings(tree: ast.AST, literals: dict[str, ast.expr]) -> list[str]:
    # 中文说明
    # 单元格通过 `show_with_alt` 和 `show_plotly_with_alt` 提供给读者的所有替代文本。
    """Every alt text the cell hands a reader, from `show_with_alt` and `show_plotly_with_alt`."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in ("show_with_alt", "show_plotly_with_alt"):
            continue
        candidates = list(node.args[1:2])
        candidates += [kw.value for kw in node.keywords if kw.arg == "alt"]
        for candidate in candidates:
            text = _literal_text(candidate, literals)
            if isinstance(text, str):
                out.append(text)
    return out


DECLARED_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")

AXIS_SETTERS = frozenset(
    {"update_xaxes", "update_yaxes", "update_zaxes", "update_annotations", "update_coloraxes"}
)
NOT_FIGURES = frozenset({"legend", "add_node", "set", "dict", "SearchResult", "Indicator"})
# Plotly Express 的构造函数和本仓库的绘图辅助函数都通过 `title=` 接收描述图中内容的文字。
FIGURE_CALLS = frozenset({"update_layout", "Layout", "Figure", "figure"})


def title_nodes(tree: ast.AST):
    # 中文说明
    # 对每个图标题或副标题，逐一产出 `(node, kind)`，无论标题通过哪种方式设置。
    #
    # `kind` 为 `"title"` 或 `"subtitle"`。两者都对图的内容作出陈述，都不能通过插值嵌入计算结果，
    # 但只有主标题受字符数限制，因为副标题本来就另占一行。
    # `cme_futures/04` 在实际显示的副标题中写错了 HAC 带宽，
    # 当时没有任何检查会读取副标题。
    #
    # 设置方式包括 `add_message_title(ax, claim, subtitle=…)`、Matplotlib 的 `set_title`/`suptitle`、
    # 图级调用的 `title=`/`title_text=`，以及布局字典字面量中的 `"title"` 键。
    """Yield `(node, kind)` for each figure title or subtitle, whatever mechanism set it.

    `kind` is `"title"` or `"subtitle"`. Both are claims and neither may interpolate a computed
    value, but only a title carries the character ceiling - a subtitle is a second line by
    design. `cme_futures/04` stated a wrong HAC bandwidth in a rendered SUBTITLE, which nothing
    was reading.

    Mechanisms: `add_message_title(ax, claim, subtitle=…)`, Matplotlib `set_title`/`suptitle`,
    `title=`/`title_text=` on a figure-level call, and a `"title"` key in a layout dict literal.
    """
    seen: set[int] = set()

    def emit(node, kind):
        if node is not None and id(node) not in seen:
            seen.add(id(node))
            return [(node, kind)]
        return []

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            fn = n.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in AXIS_SETTERS or name in NOT_FIGURES:
                continue
            if name in ("set_title", "suptitle") and n.args:
                yield from emit(n.args[0], "title")
            elif name == "add_message_title" and len(n.args) >= 2:
                yield from emit(n.args[1], "title")
            for kw in n.keywords:
                if (
                    kw.arg == "title"
                    or kw.arg == "title_text"
                    and (name in FIGURE_CALLS or name.startswith("plot_"))
                ):
                    yield from emit(kw.value, "title")
                elif kw.arg == "subtitle":
                    yield from emit(kw.value, "subtitle")
        elif isinstance(n, ast.Dict):
            for key, value in zip(n.keys, n.values):
                if isinstance(key, ast.Constant) and key.value == "title":
                    yield from emit(value, "title")


def title_text(node: ast.AST) -> tuple[str | None, list[tuple[ast.AST, str]]]:
    # 中文说明
    # 对标题节点返回 (字面文本, [(插值表达式, 格式说明符)])。
    #
    # 如果标题不是就地构造的字符串，例如标题来自变量或函数调用，就返回 `None`，
    # 因为此处没有可测量长度的文本。先解开 `title=dict(text=…)`，
    # 相邻的字符串字面量则会自动拼接，较长的 Plotly 标题就是这样写的。
    """Return (literal text, [(interpolated expression, format spec)]) for a title node.

    `None` where the title is not a string built in place - a variable, a function call - in
    which case there is nothing to measure. `title=dict(text=…)` is unwrapped first, and
    adjacent string literals concatenate, which is how the long Plotly titles are written.
    """
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict":
        for kw in node.keywords:
            if kw.arg == "text":
                return title_text(kw.value)
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "text":
                return title_text(value)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, []
    if isinstance(node, ast.JoinedStr):
        text, fields = "", []
        for part in node.values:
            if isinstance(part, ast.Constant):
                text += str(part.value)
            elif isinstance(part, ast.FormattedValue):
                spec = ""
                if isinstance(part.format_spec, ast.JoinedStr):
                    spec = "".join(
                        c.value for c in part.format_spec.values if isinstance(c, ast.Constant)
                    )
                fields.append((part.value, spec))
                text += ast.unparse(part.value)
        return text, fields
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, left_fields = title_text(node.left)
        right, right_fields = title_text(node.right)
        if left is None or right is None:
            return None, []
        return left + right, left_fields + right_fields
    return None, []


def declared_names(tree: ast.AST, src: str) -> set[str]:
    # 中文说明
    # 保存已声明配置值的名称，标题可以通过插值引用这些名称。
    #
    # 这包括全大写常量，以及 papermill 的 `parameters` 单元格绑定的所有名称。声明 `N_SIMS = 1000` 后，
    # `f"Bias by scenario ({N_SIMS:,} Monte Carlo draws)"` 就是合规的标题。因此要先判断名称是否来自配置，
    # 再检查格式说明符：规则关注的是引用了什么值，
    # 而非该值以什么格式显示。
    """Names holding declared configuration, which a title may interpolate.

    ALL-CAPS constants and whatever the papermill `parameters` cell binds. `N_SIMS = 1000`
    makes `f"Bias by scenario ({N_SIMS:,} Monte Carlo draws)"` legitimate, which is why this
    is tested before the format spec: the rule is about which value is named, not how it is
    rendered.
    """
    declared = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and DECLARED_NAME.match(n.id)
    }
    return declared | parameter_cell_names(src)


def numeric_names(tree: ast.AST, declared: set[str]) -> set[str]:
    # 中文说明
    # 笔记本绑定到自身代码所算出的数值的名称。
    #
    # 这一区别使 `f"{ratio}x as wide"` 即使没有格式说明符也不被允许，
    # 而 `f"{top_symbol} order flow"` 可以使用，因为其中插入的值标明绘制的是哪个数据系列，
    # 并非计算结果。只有赋值语句右侧明确属于算术计算时才计入；如果名称绑定到下标取值或未知函数的调用，
    # 则不作处理，因为从数据中选取证券代码、日期或行情柱类型时，
    # 用的都是这些方式。
    """Names the notebook binds to a number its own code computed.

    This is what separates `f"{ratio}x as wide"` - banned even with no format spec - from
    `f"{top_symbol} order flow"`, where the interpolated value is which series is plotted
    rather than a result. Only unambiguously arithmetic right-hand sides count; a name bound
    to a subscript or an unknown call is left alone, because that is how a symbol, a date and
    a bar type are all selected out of the data.
    """

    def numeric(node) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ARITHMETIC):
                return True
            return isinstance(node.op, ast.Add) and (numeric(node.left) or numeric(node.right))
        if isinstance(node, ast.UnaryOp):
            return numeric(node.operand)
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            return name in NUMERIC_CALLS
        if isinstance(node, ast.Attribute):
            return node.attr in NUMERIC_ATTRS
        if isinstance(node, ast.Subscript):
            return numeric(node.value)
        return False

    found = set()
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign) and numeric(node.value):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None and numeric(node.value):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                found.add(target.id)
    return found - declared


def parameter_cell_names(src: str) -> set[str]:
    # 中文说明
    # papermill 的 `parameters` 单元格中绑定的名称，都属于已声明的配置。
    """Names bound in the papermill `parameters` cell, which are declared configuration."""
    lines = src.splitlines()
    names: set[str] = set()
    for i, line in enumerate(lines):
        if not (line.startswith("# %%") and "parameters" in line):
            continue
        body = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith("# %%"):
            body.append(lines[j])
            j += 1
        try:
            cell = ast.parse("\n".join(body))
        except SyntaxError:
            continue
        names |= {
            n.id for n in ast.walk(cell) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
    return names


def check_titles(path: Path, src: str) -> list[str]:
    # 中文说明
    # 对所有标题设置方式执行 A9 检查：不得通过插值嵌入计算结果，主标题最多 75 个字符。
    """A9 over every title mechanism: no interpolated result, and 75 characters."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"{path}: source does not parse, so figure titles were not checked: {exc}"]
    declared = declared_names(tree, src)
    computed = numeric_names(tree, declared)
    problems = []
    for node, kind in title_nodes(tree):
        text, fields = title_text(node)
        if text is None:
            continue
        for expr, spec in fields:
            # N4 允许引用配置中声明的值。只使用已声明名称的算术表达式仍然表示由配置决定的量：
            # `4 * DECISION_CYCLE` 表达的内容完全由
            # `DECISION_CYCLE` 决定，只有配置改变时才随之改变，因此也适用同一例外。
            # 如果没有这个例外，语料中阶段 03 的四个副标题就会被报告为含有计算值，
            # 每一条都得由审阅者单独判断。
            if _names_all_declared(expr, declared):
                continue
            if DATETIME_SPEC.search(spec):
                continue
            if NUMERIC_SPEC.search(spec):
                why = f"a numeric format spec ({spec!r})"
            elif isinstance(expr, ast.Name) and expr.id in computed:
                why = "a name the notebook binds to a computed number"
            elif not isinstance(
                expr, (ast.Name, ast.Attribute, ast.Subscript)
            ) and _is_numeric_expr(expr):
                why = "an arithmetic expression"
            else:
                continue
            problems.append(
                f"{path}:{node.lineno}: figure {kind} interpolates a computed value "
                f"({ast.unparse(expr)!r}, {why}); the {kind} says what the figure shows, "
                f"the number stays in the chart"
            )
        # 副标题本来就另占一行，因此字符数上限只适用于主标题。
        if kind != "title":
            continue
        head = TITLE_SUBTITLE_SPLIT.split(text)[0]
        plain = " ".join(HTML_TAG.sub("", head).split())
        if len(plain) > TITLE_MAX_CHARS:
            problems.append(
                f"{path}:{node.lineno}: figure title is {len(plain)} chars "
                f"(max {TITLE_MAX_CHARS}); it wraps across the plot"
            )
    return problems


def _names_all_declared(node: ast.AST, declared: set[str]) -> bool:
    # 中文说明
    # 如果 `node` 只读取已声明的配置，则返回 True，此时适用 N4 的例外规定。
    #
    # 单独引用一个已声明的名称符合条件，仅由已声明名称和字面量构成的算术表达式也符合条件。
    # 函数调用、下标取值和属性访问都不符合：`len(cols)` 和 `summary["n"]` 取值的范围超出了配置，
    # 可能读到笔记本计算出的结果。
    """True where `node` reads only declared configuration, so N4's carve-out applies.

    A bare declared name qualifies, and so does arithmetic built solely from declared names and
    literals. A call, subscript or attribute does not: `len(cols)` and `summary["n"]` reach past
    the configuration into whatever the notebook computed.
    """
    if isinstance(node, ast.Name):
        return node.id in declared
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float))
    if isinstance(node, ast.BinOp):
        return _names_all_declared(node.left, declared) and _names_all_declared(
            node.right, declared
        )
    if isinstance(node, ast.UnaryOp):
        return _names_all_declared(node.operand, declared)
    return False


def _is_numeric_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ARITHMETIC)
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        return name in NUMERIC_CALLS
    return False


def _is_name(node: ast.expr, name: str) -> bool:
    # 中文说明
    # `display(...)` 和 `IPython.display.display(...)` 是同一个调用。
    """`display(...)` and `IPython.display.display(...)` are the same call."""
    return (isinstance(node, ast.Name) and node.id == name) or (
        isinstance(node, ast.Attribute) and node.attr == name
    )


def _format_spec_text(node: ast.FormattedValue) -> str:
    # 中文说明
    # 插值表达式中格式说明符的字面文本，没有则为 ""。
    #
    # 格式说明符本身也可包含插值（`f"{x:.{digits}f}"`）。这里只能读出其中的字面量部分，
    # 但这已足以区分 strftime 格式和数值格式。
    """The literal text of an interpolation's format spec, or "".

    A spec can itself interpolate (`f"{x:.{digits}f}"`); only its literal parts are readable
    here, which is enough to tell a strftime spec from a numeric one.
    """
    if node.format_spec is None:
        return ""
    return "".join(
        part.value
        for part in node.format_spec.values
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
    )


def generated_markdown_values(src: str):
    # 中文说明
    # 对插入 `display(Markdown(...))` 的每个值，逐一产出 (line, expr, format_spec)。
    #
    # 一并传出格式说明符，是因为对于 `min`/`max`，可以凭它区分统计量和日期范围。
    # 只有在这里才能从 `FormattedValue` 上取得格式说明符；等调用方拿到表达式时，
    # 说明符就已不在其中。
    """Yield (line, expr, format_spec) for each value interpolated into `display(Markdown(...))`.

    The format spec rides along because for `min`/`max` it is the evidence that separates a
    statistic from a date span, and it is only available here, on the `FormattedValue` - by
    the time the caller has the expression it is gone.
    """
    for offset, body, _tagged in code_cells(src):
        try:
            tree = ast.parse(dedent_cell(body))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _is_name(node.func, "display")):
                continue
            for arg in node.args:
                if not (isinstance(arg, ast.Call) and _is_name(arg.func, "Markdown")):
                    continue
                for value in arg.args:
                    for sub in ast.walk(value):
                        if isinstance(sub, ast.FormattedValue):
                            yield offset + node.lineno - 1, sub.value, _format_spec_text(sub)


def _reads_a_datetime(expr: ast.AST) -> bool:
    # 中文说明
    # 判断 `expr` 是否通过 pandas 或 polars 的日期时间访问器取值。
    #
    # 本仓库使用 `.date()` 和 `.dt.` 两种写法。两者都表明该值是时间戳，
    # 检查器无须根据列名猜测。
    """Whether `expr` reaches through a pandas or polars datetime accessor.

    `.date()` and `.dt.` are the two spellings in this repository. Both say the value is a
    timestamp without the checker having to guess from a column name.
    """
    return any(
        isinstance(node, ast.Attribute) and node.attr in ("date", "dt") for node in ast.walk(expr)
    )


def aggregating_calls(expr: ast.AST, format_spec: str = "") -> list[str]:
    # 中文说明
    # 按源码顺序列出 `expr` 执行的不同聚合操作，没有则返回空列表。
    #
    # 同一种聚合只列一次，不逐次报告调用，因为两个均值的比值只出现在一个句子中，
    # 只需一处修复，报告两次会让人以为有两处问题。
    """The distinct aggregations `expr` performs, in source order, or an empty list.

    Distinct rather than one per call, because a ratio of two means is one sentence with one
    fix and reporting it twice reads as two.
    """
    temporal = bool(DATE_FORMAT.search(format_spec)) or _reads_a_datetime(expr)
    found: list[str] = []
    for node in ast.walk(expr):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in AGGREGATING or name in found:
            continue
        if name in EXTREMA and (temporal or len(node.args) >= 2):
            continue
        found.append(name)
    return found


def recomputed_sites(path: Path, src: str) -> list[tuple[str, str]]:
    # 中文说明
    # A11：找出在生成时直接做聚合、没有读取已绑定值的每个句子。
    #
    # 返回 (key, message)。键取表达式还原成的源码文本，而不用行号，
    # 因为下方的允许清单在笔记本重新执行或单元格移动后仍须有效。
    """A11: every generated sentence that aggregates instead of reading a bound value.

    Returns (key, message). The key is the unparsed expression, not a line number, because
    the allowlist below has to survive a notebook being re-executed and its cells moving.
    """
    out: list[tuple[str, str]] = []
    for line, expr, format_spec in generated_markdown_values(src):
        names = aggregating_calls(expr, format_spec)
        if not names:
            continue
        calls = ", ".join(repr(n) for n in names)
        out.append(
            (
                ast.unparse(expr),
                f"{path}:{line}: generated prose aggregates rather than reads a value: "
                f"{ast.unparse(expr)!r} calls {calls} inside the f-string, so nothing above "
                f"it holds the number the reader is shown; bind it first",
            )
        )
    return out


def check_source(path: Path, src: str) -> list[str]:
    # 中文说明
    # 本仓库用作合并门槛的两项条款是 A9（图标题）和 A10（图描述）。
    """The two clauses this repository gates: A9 figure titles, A10 figure descriptions."""
    return check_titles(path, src) + check_layout_claims(path, src)


def check_layout_claims(path: Path, src: str) -> list[str]:
    # 中文说明
    # 图的布局描述必须与实际构建该图的绘图调用一致。
    """A description of a figure's layout must match the calls that build it."""
    marks = [
        (offset, body, kind)
        for offset, body, kind in (
            *[(o, b, "code") for o, b, _ in code_cells(src)],
            *[(o, t, "markdown") for o, t, _ in markdown_cells(src)],
        )
    ]
    marks.sort(key=lambda m: m[0])
    problems = []
    for index, (offset, body, kind) in enumerate(marks):
        if kind != "code":
            continue
        try:
            tree = ast.parse(dedent_cell(body))
        except SyntaxError:
            continue
        drawn, called, bars, looped = _drawn_kinds(tree)
        # 只从能识别出绘图调用的单元格开始向前扩展检查范围。如果图由辅助函数返回，
        # 检查器就看不到该单元格绘制了什么，从那里往回查，
        # 会把替代文本错误地关联到碰巧出现在前面的那幅图。
        if drawn and not _constructs_a_figure(tree):
            back = index - 1
            steps = 0
            while back >= 0 and steps < MAX_CELLS_BACK:
                if marks[back][2] == "code":
                    try:
                        earlier = ast.parse(dedent_cell(marks[back][1]))
                    except SyntaxError:
                        break
                    more_drawn, more_called, more_bars, more_looped = _drawn_kinds(earlier)
                    drawn |= more_drawn
                    called |= more_called
                    bars += more_bars
                    looped = looped or more_looped
                    steps += 1
                    if _constructs_a_figure(earlier):
                        break
                back -= 1
        if not drawn:
            continue
        literals = _cell_literals(tree)
        # 替代文本字符串作为单元格自身的文本接受检查。图前后的 Markdown 则是读者用来解读同一幅图的正文。
        # 前后两个相邻单元格都要检查，因为“读图说明”写在图下方
        # 和写在图上方同样常见。
        sources = [(offset, "alt text", text) for text in _alt_strings(tree, literals)]
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(marks) and marks[neighbour][2] == "markdown":
                sources.append((marks[neighbour][0], "prose", marks[neighbour][1]))
        for line, where, text in sources:
            seen: set[str] = set()
            for sentence in _claim_sentences(text):
                for pattern, required in LAYOUT_CLAIMS_COMPILED:
                    match = pattern.search(sentence)
                    # 只有替代文本需要接受图表类型是否正确的检查。图前后的 Markdown
                    # 经常提到其他图，而且没有指示词。例如，
                    # `cme_futures/06_linear` 在一个 `go.Scatter` 单元格上方写着
                    # “该条形图混合了三种估计量”，指的是往前两节的条形图。
                    # 如果检查器把这类句子当作对相邻单元格的描述，
                    # 每个案例研究都会出现一次误报。替代文本没有这样的第二个指代对象：
                    # 它只描述一幅图，供看不到这幅图的读者阅读。
                    if where != "alt text":
                        continue
                    if not match or required in drawn or required in seen:
                        continue
                    seen.add(required)
                    problems.append(
                        f"{path}:{line}: figure {where} claims {match.group(0)!r}, and the "
                        f"cell draws {', '.join(sorted(called))} - no {required}"
                    )
                if (
                    GROUPING_CLAIM.search(sentence)
                    and "bar" in drawn
                    and bars < 2
                    and not looped
                    and "grouping" not in seen
                ):
                    seen.add("grouping")
                    problems.append(
                        f"{path}:{line}: figure {where} describes bars in groups, and the cell "
                        f"makes one bar call over one series, so there is no within-group "
                        f"comparison"
                    )
                # 仅在图中只有条形时检查。`factor_zoo_validation`
                # 将一个 `errorbar` 子图与一个 `barh` 子图并列，并称标记位于
                # “略微错开的高度”。这里说的是标记在共用坐标轴上的位置，
                # 描述正确。
                if (
                    HEIGHT_CLAIM.search(sentence)
                    and "bar_horizontal" in drawn
                    and "bar_vertical" not in drawn
                    and not (drawn - {"bar", "bar_horizontal", "histogram"})
                    and "height" not in seen
                ):
                    seen.add("height")
                    problems.append(
                        f"{path}:{line}: figure {where} calls a horizontal bar's extent its "
                        f"height; `barh` bars have a length"
                    )
    return problems


# 下面每对用例中，违规的一例取自 `20_strategy_synthesis/05_portfolio_allocation.py` 的
# `7567504a~1` 版本，合规的一例取自 `7567504a` 版本的同一单元格，审计发现的问题已在该版本中手动修正。
# 规则就是用这些正反成对的用例校准的：为了消除下列误报，
# 曾先后五次尝试缩小规则的匹配范围，其中两次在消除误报的同时，也悄然漏掉了真正的问题。
# 因此，这份清单中尤其有价值的是必须报告零个问题的那一半用例。每一例
# 都是本仓库中真实存在、曾被旧版规则错误报告的句子。今后若通过放宽豁免条件来“修复”误报，
# 就必须确保所有这些用例的报告数仍然为零，
# 才算真正修好。
HEATMAP_CELL = (
    "# %%\n"
    "im = ax.imshow(matrix, cmap=cmap, aspect='auto')\n"
    "fig.colorbar(im, ax=ax, label='Sharpe Ratio', shrink=0.8)\n"
    "show_with_alt(\n"
    "    fig,\n"
    "    {alt!r},\n"
    ")\n"
)
GROUPED_BARS_ALT = (
    "Grouped bars comparing the Sharpe of each of the most common allocators within each "
    "case study, so the height differences within a group show how much the allocator "
    "choice moved the result."
)
HEATMAP_ALT = (
    "Heatmap with one row per case study and one column per allocator, each cell annotated "
    "with that pair's Sharpe and coloured red through green over the range minus one to one."
)
BARH_CELL = (
    "# %%\n"
    "bars = ax.barh(\n"
    "    best_data['display_name'],\n"
    "    best_data['sharpe'],\n"
    "    color=[colors_map.get(a, 'steelblue') for a in best_data['allocator']],\n"
    ")\n"
    "show_with_alt(fig, 'One horizontal bar per case study.')\n"
)
GROUPED_PROSE = (
    "# %% [markdown]\n"
    "# **Reading the chart**: one group of bars per case study, one bar per allocator, all on\n"
    "# a shared Sharpe axis. The height differences within a group are what the allocator\n"
    "# choice is worth for that case study.\n"
)
DESCRIPTIVE_PROSE = (
    "# %% [markdown]\n"
    "# **Reading the chart**: one horizontal bar per case study, whose length is the Sharpe of\n"
    "# that case study's best allocator. Because each bar is already a maximum over\n"
    "# allocators, the heatmap below is where the within-case comparison is read.\n"
)

# 每个用例的格式为 (标签, 源码, 预期报告数, 每组报告必须包含的短语)。
# 短语与数量同样重要：两条规则会在同一单元格上触发。如果不明确要求出现有关高度的消息，
# 两条分组报告也足以让一个预期报告两项问题的用例通过。
# A9 自测用例。下面四例取自全面检查各类标题设置方式时所做的修正：
# 一例在标题中通过插值写入夏普比率
# （`sp500_equity_option_analytics/19_holdout_backtest`），一例的标题长达 106 个字符，
# 换行占用了绘图区（`etfs/09_dl_lstm`）。另外两例都不应触发规则：一例引用配置声明的值，
# 符合 N4 的例外规定；另一例使用日期，如果规则不先检查日期时间格式说明符，
# 就会把它误判为整数格式。
A9_COMPUTED_TITLE = (
    "# %%\n"
    "sharpe = returns.mean() / returns.std()\n"
    "fig.update_layout(title=f'Holdout equity curve, Sharpe {sharpe:.2f}')\n"
)
A9_LONG_TITLE = (
    "# %%\n"
    "fig.update_layout(title='Peak-checkpoint cross-sectional information coefficient on the "
    "validation split for every configured model family')\n"
)
A9_DECLARED_TITLE = (
    "# %%\n"
    "DECISION_CYCLE = 15\n"
    "fig.update_layout(title=f'Forward returns over {4 * DECISION_CYCLE} minutes')\n"
)
A9_DATE_TITLE = (
    "# %%\n"
    "sample_date = options['timestamp'].max()\n"
    "fig.update_layout(title=f'Implied volatility surface as of {sample_date:%Y-%m-%d}')\n"
)

CASES: list[tuple[str, str, int, tuple[str, ...]]] = [
    (
        "a figure title interpolating a Sharpe the same cell computed",
        A9_COMPUTED_TITLE,
        1,
        ("interpolates a computed value", "the number stays in the chart"),
    ),
    (
        "a figure title past the 75-character ceiling",
        A9_LONG_TITLE,
        1,
        ("it wraps across the plot",),
    ),
    (
        "a figure title naming a quantity the configuration declares",
        A9_DECLARED_TITLE,
        0,
        (),
    ),
    (
        "a figure title carrying a date, whose format spec ends in an integer type",
        A9_DATE_TITLE,
        0,
        (),
    ),
    (
        "alt text naming a chart the cell never draws",
        HEATMAP_CELL.format(alt=GROUPED_BARS_ALT),
        1,
        ("claims 'Grouped bars'", "no bar"),
    ),
    (
        "alt text naming the chart the cell does draw",
        HEATMAP_CELL.format(alt=HEATMAP_ALT),
        0,
        (),
    ),
    (
        "bars described in groups, and the height of a horizontal bar, over one `barh` call",
        BARH_CELL + GROUPED_PROSE,
        2,
        ("describes bars in groups", "its height"),
    ),
    (
        "the corrected prose for that same cell reports neither",
        BARH_CELL + DESCRIPTIVE_PROSE,
        0,
        (),
    ),
    (
        "Plotly Express groups within one call, so its grouped-bars alt text is honest",
        "# %%\n"
        "fig = px.bar(weights_long, x='symbol', y='Weight', color='Portfolio', barmode='group')\n"
        "show_with_alt(fig, 'Grouped bars of portfolio weight per ETF for the five "
        "allocations.')\n",
        0,
        (),
    ),
    (
        "a stacked Matplotlib bar is not one series",
        "# %%\n"
        "ax.bar(x, lower, color=COLORS['blue'])\n"
        "ax.bar(x, upper, bottom=lower, color=COLORS['amber'])\n"
        "show_with_alt(fig, 'Grouped bars with one group per sector.')\n",
        0,
        (),
    ),
    (
        "markers really do sit at offset heights where a figure is not only bars",
        "# %%\n"
        "axes[0].errorbar(naive, rows, xerr=naive_se, fmt='o')\n"
        "axes[1].barh(rows, counts, color=COLORS['blue'])\n"
        "show_with_alt(fig, 'The left panel plots each factor twice at slightly offset "
        "heights; the right panel is a horizontal bar chart of the control counts.')\n",
        0,
        (),
    ),
    (
        "a sentence pointing at another figure is not a claim about this one",
        "# %%\n"
        "ax.barh(rows, values)\n"
        "show_with_alt(fig, 'One bar per case study. The heatmap below reports every "
        "allocator per case study.')\n",
        0,
        (),
    ),
    (
        "markdown naming another figure's chart type is not held to this cell",
        "# %% [markdown]\n"
        "# The bar chart mixes three estimators. Tracing IC across the Ridge penalty alone\n"
        "# isolates the effect of shrinkage.\n"
        "# %%\n"
        "fig_alpha.add_trace(go.Scatter(x=alphas, y=ics, mode='lines'))\n"
        "show_with_alt(fig_alpha, 'One line per label over the Ridge penalty.')\n",
        0,
        (),
    ),
    (
        "an error-bar chart is not a bar chart claim",
        "# %%\n"
        "ax.errorbar(features, ic_mean, yerr=ic_std, fmt='o')\n"
        "show_with_alt(fig, 'An error-bar chart with the eight selected features along the "
        "horizontal axis.')\n",
        0,
        (),
    ),
    (
        "bars satisfy a histogram claim, because a discrete histogram is drawn with bars",
        "# %%\n"
        "fig.add_trace(go.Bar(x=counts['bar_count'], y=counts['len']))\n"
        "show_with_alt(fig, 'A histogram of how many hourly bars each daily session "
        "contains.')\n",
        0,
        (),
    ),
    (
        "a figure built across cells is read back to its constructor",
        "# %%\n"
        "fig = make_subplots(rows=1, cols=2)\n"
        "fig.add_trace(go.Bar(x=ic, y=names, orientation='h'), row=1, col=1)\n"
        "# %%\n"
        "fig.add_trace(go.Scatter(x=naive, y=hac, mode='markers'), row=1, col=2)\n"
        "show_with_alt(fig, 'Two panels. On the left, a horizontal bar chart of the average "
        "daily rank IC. On the right, a scatter plot of the two t-statistics.')\n",
        0,
        (),
    ),
    (
        "a cell that draws nothing does not borrow the previous figure's kinds",
        "# %%\n"
        "ax.plot(dates, values)\n"
        "# %%\n"
        "fig = plot_characteristic_coverage(panel)\n"
        "show_with_alt(fig, 'Histogram of the number of characteristics reported per firm.')\n",
        0,
        (),
    ),
    (
        "A11 generated prose that aggregates instead of reading a bound value",
        "# %%\ndisplay(Markdown(f'The strategy earns {returns.mean() * 252:.2%} a year.'))\n",
        1,
        ("aggregates rather than reads a value",),
    ),
    (
        "A11 a value bound before the display is what the rule asks for",
        "# %%\n"
        "annual = returns.mean() * 252\n"
        "ax.axhline(annual)\n"
        "display(Markdown(f'The strategy earns {annual:.2%} a year.'))\n",
        0,
        (),
    ),
    (
        "A11 a two-argument max is a clamp, not a statistic",
        "# %%\ndisplay(Markdown(f'Scaled by {value / max(denominator, 1e-08):.2f}.'))\n",
        0,
        (),
    ),
    (
        "A11 a first and last timestamp is the extent of the data, not a result",
        "# %%\ndisplay(Markdown(f'Covers {idx.min():%Y-%m-%d} through {idx.max():%Y-%m-%d}.'))\n",
        0,
        (),
    ),
]


def selftest() -> int:
    # 中文说明
    # 每条规则都必须用实例验证：该触发时会触发，不该触发时不会触发。如果测试只有不应触发的用例，
    # 那么即使检查始终查不出问题也不会失败，这样的测试什么也证明不了。
    """Every rule must be shown firing AND not firing. A check with only no-hit evidence
    cannot fail, which is evidence of nothing."""
    failures = 0
    for label, src, expected, must_say in CASES:
        path = Path("<selftest>")
        got = check_source(path, src) + [m for _, m in recomputed_sites(path, src)]
        missing = [phrase for phrase in must_say if not any(phrase in g for g in got)]
        if len(got) != expected or missing:
            failures += 1
            if len(got) != expected:
                # 显示文字：失败 `{label}`：预期报告 `{expected}` 项问题，实际报告 `{len(got)}` 项
                print(f"FAIL {label}: expected {expected} finding(s), got {len(got)}")
            for phrase in missing:
                # 显示文字：失败 `{label}`：没有报告包含 `{phrase!r}`
                print(f"FAIL {label}: no finding says {phrase!r}")
            for problem in got:
                print(f"      {problem}")
        else:
            print(f"ok   {label}")
    fired = sum(1 for _, _, n, _ in CASES if n)
    clean = len(CASES) - fired
    # 显示文字：共 `{len(CASES)}` 个用例：`{fired}` 个必须触发，`{clean}` 个不得触发，`{failures}` 个失败
    print(f"\n{len(CASES)} cases: {fired} that must fire, {clean} that must not, {failures} failed")
    return 1 if failures else 0


def notebook_sources(roots: list[Path]) -> list[Path]:
    # 中文说明
    # 只收集成对的笔记本源文件，不包含其他文件。
    #
    # 笔记本源文件是指同目录下有配套 `.ipynb` 已提交到仓库的 `.py` 文件。显式指定的文件
    # 按原样接受，因此也可以直接检查临时副本。
    #
    # 仅凭 `# %%` 标记不足以识别笔记本，这一区别会影响检查结果。`tests/` 下有十个文件
    # 把笔记本源码放在字符串中用作测试样例，其中三个样例故意写错替代文本，以验证测试能发现错误。
    # 如果按标记筛选，这些文件就会被当作笔记本交给检查器。这样一来，以后只要增加一个
    # 故意写错图描述的测试样例，就会导致这项合并检查失败。本仓库的实测结果是：495 个文件含有该标记，
    # 484 个有配套的 `.ipynb`，其余 11 个是十个测试文件和 `sync_notebooks.py`。
    # 按文件配对筛选不会漏掉任何笔记本，包括三个有 `.ipynb` 却没有 jupytext 文件头的笔记本。
    # 因此，判断依据是文件配对，而非文件头。
    #
    # 跳过名称以点开头的目录：仅 `.venv` 中就有数万个文件，其中没有一个是笔记本。
    # 旧版检查器曾扫描一份包含该目录的仓库工作副本，
    # 结果报告了 arviz、torch 和 econml 中的标题违规。
    """Every paired notebook source, and nothing else.

    A notebook source is a `.py` with a committed `.ipynb` beside it. A named file is taken
    as given, so a scratch copy can still be checked directly.

    The `# %%` marker alone is not enough, and the difference is not cosmetic. Ten files
    under `tests/` carry notebook source as string fixtures, three of them alt text written
    to be wrong so a test can catch it, and a marker filter hands those to this checker as
    though they were notebooks - a fixture added later would red this gate for describing a
    figure incorrectly on purpose. Measured over this repository: 495 files match the marker,
    484 have a paired `.ipynb`, and the 11 that do not are ten tests and `sync_notebooks.py`.
    Not one notebook is lost, including the three that carry an `.ipynb` and no jupytext
    header, which is why the pair and not the header is the test.

    Dot-directories are skipped: `.venv` alone is tens of thousands of files and none of
    them is a notebook, and pointed at a checkout that has one, an earlier checker reported
    title violations from arviz, torch and econml.
    """
    out: list[Path] = []
    for root in roots:
        if root.is_file():
            out.append(root)
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part.startswith(".") for part in path.parts):
                continue
            if path.with_suffix(".ipynb").exists():
                out.append(path)
    return out


ALLOWLIST = Path(__file__).resolve().parents[2] / ".github/ci/figure-prose-recomputed.txt"


def read_allowlist(repo: Path) -> set[tuple[str, str]]:
    # 中文说明
    # A11 已知的问题位置，格式为 (笔记本源文件, 表达式)。
    #
    # 如果文件为空或不存在，则每一处这类用法都算违规，这是规则最终应达到的状态。
    # 一开始还做不到这一点：修复时需要在 `display()` 之前把值绑定到变量，
    # 这会改动代码单元格，在重新执行笔记本之前，其输出都是过时的。
    # 将已有问题列入清单，就能拦住新增问题，又不必为此重新执行笔记本。
    # 之后，无论出于什么原因再次运行某份笔记本，都应删除它对应的清单条目。
    """The sites A11 already knows about, as (notebook source, expression).

    An empty or absent file means every site is a violation, which is the state this rule
    should end in. It is not the state it starts in: the fix binds a name before the
    `display()`, which is a code-cell change, so the notebook is stale until it is
    re-executed. Listing the sites that exist today gates the rule against new ones at no
    re-execution cost, and each listed line goes when its notebook is next run for any reason.
    """
    if not ALLOWLIST.exists():
        return set()
    out: set[tuple[str, str]] = set()
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        line = line.rstrip()
        rel, _, key = line.partition("\t")
        if key:
            out.add((rel.strip(), key))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "paths", nargs="*", type=Path, help="files or directories (default: the repo root)"
    )
    ap.add_argument(
        "--selftest", action="store_true", help="prove the rule fires and does not fire"
    )
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    repo = Path(__file__).resolve().parents[2]
    roots = args.paths or [repo]
    allowed = read_allowlist(repo)
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for path in notebook_sources(roots):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            found = check_source(path, text)
        except OSError as exc:  # 无法读取的文件不能算作通过检查
            print(f"{path}: cannot read: {exc}", file=sys.stderr)
            return 2
        try:  # 仓库内的路径用相对路径更易读，仓库外的路径保留为绝对路径
            rel = str(path.resolve().relative_to(repo))
        except ValueError:
            rel = str(path)
        for key, message in recomputed_sites(path, text):
            seen.add((rel, key))
            if (rel, key) not in allowed:
                found.append(message)
        problems.extend(problem.replace(str(path), rel, 1) for problem in found)

    # 清单中的问题位置已不存在，说明笔记本已经修复，但对应的条目没有删除。
    # 报告这种情况能让清单逐步缩短，避免失效。否则清单就会在无人察觉的情况下与实际语料脱节，
    # 而 `.github/ci/unit-test-quarantine.txt` 从相反的方向记录的
    # 正是这类失效。
    #
    # 仅在检查整个仓库时执行。如果只检查一个文件，其余文件必然不在检查范围内，
    # 其余每个条目都会被误报为已失效。
    if roots == [repo]:
        for rel, key in sorted(allowed - seen):
            problems.append(
                f"{ALLOWLIST.relative_to(repo)}: {rel} no longer aggregates {key!r} in "
                "generated prose - delete this line"
            )

    for problem in problems:
        print(problem)
    if problems:
        # 显示文字：有 `{len(problems)}` 幅图的标题、描述或正文与实际绘制的图不符
        print(
            f"\n{len(problems)} figure(s) whose title, description or prose is not the figure drawn"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
