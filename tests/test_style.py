# 中文说明
# 共享图表样式模块的测试。
#
# 这些测试确保两项无法靠其他机制保证的约束始终成立。
#
# 在包含子图的图表中，各面板的标签在视觉上必须从属于整幅图的标题。
# Plotly 将 ``subplot_titles`` 写成注释，显式指定字号为 16pt。
# 显式值优先于模板在 ``annotationdefaults`` 中设置的任何值，所以
# 一旦在模板中调小 ``title.font.size``，仓库里所有含子图的图表都可能在没有提示的情况下
# 出现标题层级颠倒的问题。
#
# 此外，``COLOR_CYCLER`` 中的六种颜色必须让读者无论在彩色页面上，
# 还是在转成灰度的页面上，都能一一区分。第六种颜色原本是 ``slate``，也是一种
# 藏青色，因此书中每幅含六个数据系列的图表，其首尾两个系列看起来都像同一条线，
# 而当时没有任何检查发现这一点。
"""Tests for the shared figure style module.

These pin two invariants nothing else can enforce.

A subplot figure's panel labels must read as subordinate to its figure title.
Plotly writes ``subplot_titles`` as annotations with an explicit 16pt, and an
explicit value beats anything the template sets in ``annotationdefaults``, so a
template edit that lowers ``title.font.size`` silently inverts the hierarchy on
every subplot figure in the repo.

And ``COLOR_CYCLER``'s six entries must be six colours a reader can tell apart,
on the page and once the page is reduced to gray. Its sixth was ``slate``, a
second navy, so every six-series chart in the book drew its first and last
series as one line and no check anywhere noticed.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from cycler import cycler

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from utils.style import (  # noqa: E402
    _PLOTLY_SUBPLOT_TITLE_SIZE,
    COLOR_CYCLER,
    COLORS,
    GRAY_CYCLER,
    LINESTYLE_CYCLER,
    MARKER_CYCLER,
    SUBPLOT_TITLE_SIZE,
    add_message_title,
    apply_book_style,
    ml4t_palette,
    style_subplot_titles,
)

# 只有 Plotly 模板测试才需要 Plotly。这个文件过去把 Plotly 作为运行整个模块的前提，
# 这样一来，只要某台机器恰好没有安装 Plotly，下面的调色板测试也会被跳过，
# 不会有任何提示。
requires_plotly = pytest.mark.skipif(
    importlib.util.find_spec("plotly") is None, reason="plotly is not installed"
)


def _template_title_size() -> int:
    import plotly.io as pio

    return pio.templates["ml4t"].layout.title.font.size


def make_subplots(*args, **kwargs):
    from plotly.subplots import make_subplots as _make_subplots

    return _make_subplots(*args, **kwargs)


# =============================================================================
# 调色板：六个系列，六种颜色
# =============================================================================


def _lab(hexcolor: str) -> np.ndarray:
    # 中文说明
    # 求出 *hexcolor* 的 CIE L*a*b* 坐标，使颜色间的距离反映人眼感知的色差。
    #
    # RGB 距离并非如此：在 RGB 空间中，``blue`` 与 ``slate`` 的距离比
    # ``amber`` 与 ``copper`` 的距离更大，读者分不清的却是前一对。
    """CIE L*a*b* for *hexcolor*, so distance means what an eye would call distance.

    Distance in RGB does not: ``blue`` and ``slate`` sit further apart in RGB than
    ``amber`` and ``copper``, and it is the first pair a reader cannot separate.
    """
    rgb = np.array([int(hexcolor.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    )
    xyz = matrix @ linear / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _distance(a: str, b: str) -> float:
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def _gray(hexcolor: str) -> float:
    # 中文说明
    # 0-255，即对印刷页面做简单灰度转换得到的灰度值范围。
    """0-255, what a naive grayscale reduction of a printed page gives."""
    rgb = np.array([int(hexcolor.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 255 * float(linear @ np.array([0.2126, 0.7152, 0.0722])) ** (1 / 2.2)


# 20 高于 `blue`/`slate` 的色差 12.9，读者分不清这两种颜色；
# 同时又低于 `amber`/`copper` 的色差 25.7，这两种颜色一直都在调色板中，
# 看起来也确实是两种不同的颜色。设置这个下限是为了防止已知缺陷再现，
# 无需重新挑选整套配色。
SEPARABLE = 20.0


def test_six_series_get_six_colours_a_reader_can_separate():
    assert len(COLOR_CYCLER) == len(set(COLOR_CYCLER)) == 6
    worst = min(
        (_distance(a, b), a, b) for i, a in enumerate(COLOR_CYCLER) for b in COLOR_CYCLER[i + 1 :]
    )
    assert worst[0] >= SEPARABLE, f"{worst[1]} and {worst[2]} are {worst[0]:.1f} apart"


def test_the_sixth_series_is_not_a_second_navy():
    # 中文说明
    # 直接检验缺陷本身：分别在彩色和灰度下比较索引为 5 和 0 的两项。
    #
    # 两项测量都必不可少。即使把灰度差门槛设为 20，``slate`` 也能通过，
    # 但它的彩色色差只有 12.9，未能达标。如果只按灰度差挑选颜色，
    # 选出来的可能只是深浅不同的另一种藏青色。
    """The defect itself: entry 5 against entry 0, in colour and in gray.

    Both readings are needed. ``slate`` failed on colour at 12.9 while clearing any
    gray bar one might set at 20, and a colour picked to clear the gray gap alone
    could be another navy at a different weight.
    """
    navy, sixth = COLOR_CYCLER[0], COLOR_CYCLER[-1]
    assert _distance(navy, sixth) >= SEPARABLE
    # 26 是 GRAY_CYCLER 自身配色中的最小灰度差，因此对于“灰度差多大才够”，
    # 这个文件本来就有现成的答案。
    assert abs(_gray(navy) - _gray(sixth)) >= 26
    assert sixth != COLORS["slate"]


def test_a_six_series_chart_draws_six_different_colours():
    # 中文说明
    # 沿实际绘图流程进行验收测试。
    """The acceptance test, through the path a figure actually takes."""
    apply_book_style("color")
    fig, ax = plt.subplots()
    for i in range(6):
        ax.plot([0, 1], [i, i + 1], label=f"series {i}")
    drawn = [line.get_color() for line in ax.get_lines()]
    plt.close(fig)
    assert len(set(drawn)) == 6
    worst = min(_distance(a, b) for i, a in enumerate(drawn) for b in drawn[i + 1 :])
    assert worst >= SEPARABLE


def _matplotlibrc_cycle() -> list[str]:
    # 中文说明
    # 直接调用 `plt.subplots()` 时，仓库根目录下的 `matplotlibrc` 提供的颜色。
    """The colours repo-root `matplotlibrc` hands a bare `plt.subplots()`."""
    text = (Path(__file__).resolve().parents[1] / "matplotlibrc").read_text()
    line = next(
        ln
        for ln in text.splitlines()
        if ln.startswith("axes.prop_cycle") and not ln.startswith("#")
    )
    return ["#" + h.lower() for h in re.findall(r"'([0-9a-fA-F]{6})'", line)]


def test_every_cycle_in_the_repo_is_the_same_cycle():
    # 中文说明
    # 四个文件各自手工排列一份调色板，其中三份仍是旧版。
    #
    # `apply_book_style("color")` 设置的是 `COLOR_CYCLER`，本书的绘图脚本
    # 读取的也是它。这项修复的第一版只修正了这一份。但实际绘图几乎都不用它：
    # 直接调用 `plt.subplots()` 时使用的是 `matplotlibrc`，
    # 直接调用 `go.Figure()` 时使用的是 Plotly 模板的配色序列，
    # 而绘图技能要求笔记本调用的是 `ml4t_palette(categorical=True)`。
    # 这三份配色都还保留着 `slate`，分别排在第四、第三和第三位。
    # 因此，绘制这里几乎所有图表的流程，分别在画到第四个系列、第三条轨迹和
    # 第三个类别时就出现了两种藏青色难以区分的问题，根本不用等到第六个。
    """Four palettes ordered by hand in four files, and three of them held a stale one.

    `COLOR_CYCLER` is what `apply_book_style("color")` sets and what the book-figure
    scripts read, and it is the only one the first version of this fix corrected. It is
    also the one almost nothing draws from: `matplotlibrc` is what a bare
    `plt.subplots()` uses, the Plotly template colorway is what a bare `go.Figure()`
    uses, and `ml4t_palette(categorical=True)` is what the figure skill tells a notebook
    to call. All three still carried `slate` - at the fourth, third and third positions
    - so the two-navy collision arrived at four series, three traces and three
    categories rather than at six, in the paths that draw nearly every figure here.
    """
    assert _matplotlibrc_cycle() == [c.lower() for c in COLOR_CYCLER], (
        "matplotlibrc and COLOR_CYCLER disagree, so a bare plt.subplots() draws "
        "something other than the palette"
    )
    assert ml4t_palette(5, categorical=True) == COLOR_CYCLER[:5]


@requires_plotly
def test_the_plotly_colorway_is_the_same_cycle():
    import plotly.io as pio

    assert list(pio.templates["ml4t"].layout.colorway) == COLOR_CYCLER


def test_a_bare_matplotlib_figure_draws_six_different_colours():
    # 中文说明
    # 笔记本实际使用的配色：不调用样式函数，仅使用 `matplotlibrc`。
    """What a notebook actually gets: no style call, just `matplotlibrc`."""
    with plt.rc_context({"axes.prop_cycle": cycler(color=_matplotlibrc_cycle())}):
        fig, ax = plt.subplots()
        for i in range(6):
            ax.plot([0, 1], [i, i + 1])
        drawn = [line.get_color() for line in ax.get_lines()]
        plt.close(fig)
    assert len(set(drawn)) == 6
    worst = min(_distance(a, b) for i, a in enumerate(drawn) for b in drawn[i + 1 :])
    assert worst >= SEPARABLE


def test_the_degradation_cyclers_still_cover_every_hue():
    # 中文说明
    # 图表失去颜色后就靠这些样式区分各系列，因此每套备用样式都必须够用。
    """A figure that loses its colour falls back on these, so they cannot run short."""
    for fallback in (GRAY_CYCLER, LINESTYLE_CYCLER, MARKER_CYCLER):
        assert len(fallback) >= len(COLOR_CYCLER)
    assert len(set(GRAY_CYCLER)) == len(GRAY_CYCLER)
    assert len(set(MARKER_CYCLER)) == len(MARKER_CYCLER)


def test_a_long_subtitle_does_not_widen_the_figure():
    # 中文说明
    # #248 中不发出警告的那一半问题：`savefig.bbox="tight"` 会按副标题所需的空间扩展画布。
    #
    # 副标题不换行时，即使比坐标区还宽，也不会被裁切，更不会触发警告。
    # 保存的画布反而被拉宽，结果图只占整张图像左侧的四分之一，
    # 其余四分之三只有一行 9pt 的灰色文字。
    """#248's silent half: `savefig.bbox="tight"` pays for whatever the subtitle asks.

    Unwrapped, a subtitle wider than the axes did not clip and did not warn - it
    widened the saved canvas, and the plot came out in the left quarter of an image
    whose remaining three quarters held one line of 9pt gray.
    """
    fig, ax = plt.subplots(figsize=(5.833, 3.0))
    ax.plot([0, 1], [0, 1])
    # 显示文字：每个特征族读取的数据窗口都在决策前结束
    # 显示文字：各已声明特征族的回看期和信息滞后期，以交易日计；覆盖全样本，未扣除成本，采用主标签的再平衡日程及其设定的五个交易日的数据剔除间隔
    add_message_title(
        ax,
        "Every family reads a window that closes before the decision",
        subtitle=(
            "Lookback and information lag per declared family, in trading sessions, "
            "over the full sample, gross of costs, on the primary label's rebalance "
            "schedule and its configured five-session purge gap"
        ),
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    subtitle = next(
        child
        for child in ax.get_children()
        if getattr(child, "get_text", None) and "Lookback" in str(child.get_text())
    )
    assert "\n" in subtitle.get_text(), "a subtitle this long has to wrap"
    assert subtitle.get_window_extent(renderer).x1 <= fig.bbox.x1 + 1, (
        "the subtitle runs past the figure, so bbox='tight' widens the canvas to fit it"
    )
    plt.close(fig)


def test_the_source_note_does_not_land_on_the_x_axis_label():
    # 中文说明
    # `figure.text` 创建的图形对象不参与布局，因此约束布局没有为它预留空间。
    #
    # 18_transaction_costs/01_cost_taxonomy 发布的四幅图中，来源说明都盖住了
    # x 轴标签；如果刻度标签经过旋转，来源说明还会
    # 盖住这些刻度标签。
    """`figure.text` is not a laid-out artist, so constrained layout reserved nothing.

    All four figures of 18_transaction_costs/01_cost_taxonomy shipped with the source
    note drawn on top of the x-axis label and, where the ticks were rotated, on top of
    those too.
    """
    fig, ax = plt.subplots(figsize=(5.833, 3.0))
    ax.plot([0, 1], [0, 1])
    # 显示文字：毛阿尔法（基点/年）
    ax.set_xlabel("Gross alpha (bps/year)")
    # 显示文字：净阿尔法与毛阿尔法的关系
    # 显示文字：基于上述情景假设，非市场样本
    add_message_title(
        ax,
        "Net alpha against gross alpha",
        source="Scenario assumptions stated above; not a market sample",
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    note = next(
        child
        for child in fig.get_children()
        if getattr(child, "get_text", None) and "Scenario assumptions" in str(child.get_text())
    )
    note_box = note.get_window_extent(renderer)
    label_box = ax.xaxis.get_label().get_window_extent(renderer)
    assert note_box.y1 <= label_box.y0 + 1, (
        "the source note overlaps the x-axis label, so both are unreadable"
    )
    plt.close(fig)


# =============================================================================
# Plotly 模板
# =============================================================================


@requires_plotly
def test_panel_labels_stay_below_the_figure_title():
    # 中文说明
    # 这个辅助函数要确保的标题层级。
    """The hierarchy this helper exists to enforce."""
    assert _template_title_size() > SUBPLOT_TITLE_SIZE


@requires_plotly
def test_style_subplot_titles_restyles_panel_labels():
    fig = make_subplots(rows=2, cols=2, subplot_titles=["A", "B", "C", "D"])

    # 这是 Plotly 硬编码的默认值，模板无法覆盖。它也是
    # 选择器识别子图标题的特征之一，因此这项断言失败意味着辅助函数已经
    # 认不出子图标题了，不只是某个数值发生了变化。
    assert {a.font.size for a in fig.layout.annotations} == {_PLOTLY_SUBPLOT_TITLE_SIZE}

    style_subplot_titles(fig)

    assert [a.font.size for a in fig.layout.annotations] == [SUBPLOT_TITLE_SIZE] * 4
    for annotation in fig.layout.annotations:
        assert annotation.font.size < _template_title_size()


@requires_plotly
def test_style_subplot_titles_leaves_other_annotations_alone():
    # 中文说明
    # 直接调用 update_annotations() 会连这些注释的样式也一起改掉，而它们的样式必须保留。
    """A bare update_annotations() would restyle these too - it must not."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["A", "B"])
    fig.add_annotation(
        text="callout",
        x=0.5,
        y=0.5,
        xref="x",
        yref="y",
        showarrow=True,
        font={"size": 22, "color": "#ff0000"},
    )
    # 这条无箭头注释使用 paper 坐标，简单检查 xref 会漏掉这种情况。
    fig.add_annotation(
        text="source",
        x=0,
        y=-0.1,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 9},
    )

    style_subplot_titles(fig)

    by_text = {a.text: a for a in fig.layout.annotations}
    assert by_text["A"].font.size == SUBPLOT_TITLE_SIZE
    assert by_text["B"].font.size == SUBPLOT_TITLE_SIZE
    assert by_text["callout"].font.size == 22
    assert by_text["callout"].font.color == "#ff0000"
    assert by_text["source"].font.size == 9


@requires_plotly
def test_style_subplot_titles_spares_a_note_sharing_the_paper_signature():
    # 中文说明
    # 这条注释几乎会被误判：使用 paper 坐标，无箭头，底部锚定，水平居中。
    #
    # 除了 Plotly 的 16pt 字号，它具备子图标题的所有特征。仅凭
    # 参考坐标系和锚点匹配的选择器会把它的样式也改掉。
    """The near-miss: paper-referenced, arrowless, bottom-anchored, centered.

    Everything a subplot title has except Plotly's 16pt. A selector built on the
    reference frame and anchors alone would restyle this.
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=["A", "B"])
    fig.add_annotation(
        text="source",
        x=0.5,
        y=-0.12,
        xref="paper",
        yref="paper",
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        font={"size": 9, "color": "#333333"},
    )

    style_subplot_titles(fig)

    by_text = {a.text: a for a in fig.layout.annotations}
    assert by_text["source"].font.size == 9
    assert by_text["source"].font.color == "#333333"
    assert by_text["A"].font.size == SUBPLOT_TITLE_SIZE


@requires_plotly
def test_style_subplot_titles_applies_once():
    # 中文说明
    # 调整过样式的标签不再具有 16pt 这一特征，因此第二次调用不会产生任何变化。
    """A restyled label loses the 16pt signature, so a second call does nothing."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["A", "B"])
    style_subplot_titles(fig)
    style_subplot_titles(fig, size=30)
    assert {a.font.size for a in fig.layout.annotations} == {SUBPLOT_TITLE_SIZE}


@requires_plotly
def test_style_subplot_titles_is_chainable():
    fig = make_subplots(rows=1, cols=2, subplot_titles=["A", "B"])
    assert style_subplot_titles(fig) is fig


@requires_plotly
def test_style_subplot_titles_accepts_an_explicit_size():
    fig = make_subplots(rows=1, cols=2, subplot_titles=["A", "B"])
    style_subplot_titles(fig, size=11)
    assert {a.font.size for a in fig.layout.annotations} == {11}
