# 中文说明
# ML4T 可视化样式。
#
# 为全书图表提供标准调色板、matplotlib rcParams、Plotly 模板
# 和绘图辅助函数。
#
# ## 自动应用样式（Matplotlib）
#
# 从仓库根目录运行时，会自动应用 ML4T 样式。
# matplotlib 会先加载仓库根目录中的 ``matplotlibrc`` 文件，
# 再加载其他配置。无需导入模块或调用函数。
#
# ## 显式引用颜色
#
#     from utils.style import COLORS
#     ax.plot(x, y, color=COLORS['blue'])
#     ax.axhline(0, color=COLORS['amber'], linestyle='--')
#
# ## Plotly
#
#     import plotly.io as pio
#     pio.templates.default = "ml4t"  # 导入时自动注册
"""ML4T Visualization Style.

Canonical color palette, matplotlib rcParams, Plotly template, and chart
helpers for all book visualizations.

## Automatic Styling (Matplotlib)

ML4T style is applied automatically when running from repo root.
The ``matplotlibrc`` file in the repo root is loaded by matplotlib
before any other config. No imports or function calls needed.

## Explicit Color References

    from utils.style import COLORS
    ax.plot(x, y, color=COLORS['blue'])
    ax.axhline(0, color=COLORS['amber'], linestyle='--')

## Plotly

    import plotly.io as pio
    pio.templates.default = "ml4t"  # Auto-registered on import
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# =============================================================================
# ML4T 调色板
# =============================================================================
# 与 ml4t.io 网站的视觉标识一致

COLORS = {
    # 主色调蓝色系（核心视觉标识）
    "blue": "#0a1628",  # 深蓝色 - 重点强调、主要数据
    "blue_light": "#152238",  # 较浅的蓝色 - 次要元素
    "slate": "#1a2d4a",  # 中蓝色 - 第三级元素、网格线
    # 银色系（背景、文字）
    "silver": "#F8F8F6",  # 浅银色 - 深色背景上的文字、高亮元素
    "silver_muted": "#e8e8e6",  # 柔和的银色 - 边框、不突出的元素
    # 暖色系点缀色（高亮、强调）
    "amber": "#D4A84B",  # 暖琥珀色 - 行动号召元素、需要重点突出的内容
    "amber_light": "#E4B85B",  # 较浅的琥珀色 - 悬停状态
    "copper": "#C87533",  # 铜色 - 次要点缀色
    # 语义色（表达数据含义）
    "positive": "#10b981",  # 表示成功的绿色 - 利润、收益
    "negative": "#ef4444",  # 表示错误的红色 - 亏损（慎用！）
    "neutral": "#334155",  # 石板灰 - 中性元素
    "recede": "#94a3b8",  # 浅石板灰 - 不应比数据更醒目的结构元素
    # 背景
    "bg_light": "#FAFAF9",  # 暖灰白色（浅色模式）
    "bg_dark": "#0a1628",  # 深蓝色（深色模式）
}

# 印刷用的对应灰度值
GRAYSCALE = {
    "blue": 0.10,  # ~10% 灰度（很暗）
    "slate": 0.25,  # ~25% 灰度
    "amber": 0.65,  # ~65% 灰度
    "silver": 0.97,  # ~97% 灰度（接近白色）
}

# 供 `axes.prop_cycle` 区分类别的属性循环。印刷版将 GRAY_CYCLER
# 与 LINESTYLE_CYCLER 配合使用，使黑白图仍清晰可辨。彩色版仅靠
# 色相区分（不搭配线型，见 apply_book_style）。颜色排序时，
# 优先让前 4 项在视觉上容易区分（多数图表的系列数
# <=4）。GRAY_CYCLER 沿用 GRAY_FILLS 的视觉权重顺序（将次要系列的灰色调浅
# 至 #808080，以提高印刷对比度），同时确保每种颜色都足够深，
# 在白底上绘成线条时仍清晰可见。
#
# 第六项原为 `slate`，也是一种藏青色：它与 `blue` 的 CIEDE2000 色差仅为 8.1，
# 页面转为灰度后，两者的灰度值分别为 48 和 28。因此，每张含六个系列的图中，
# 首尾两个系列的线条看上去都像同一条线。读者在阶段 03 的覆盖情况图中看到的就是这种效果，
# 第 16 章期货回测中的六个品种也是如此。
# 在既定调色板中，只有 `recede` 在这两项指标上都与藏青色明显不同：
# CIEDE2000 色差为 50.1，灰度值分别为 160 和 28。它在彩色图中也很容易与
# 其余五种颜色区分（最接近的是 `positive`，色差为 30.6）。由于颜色较浅，
# 它所表示的系列在视觉上最不突出。这是加入第六个系列的代价，颜色列表到此为止。
# 超过六个系列时，应将色相与线型搭配使用（见
# case_studies/utils/feature_engineering.py 中的 `_cycle`），不要再扩充此列表。
COLOR_CYCLER = [
    COLORS["blue"],  # 藏青色   - 主要系列
    COLORS["amber"],  # 金色   - 次要系列
    COLORS["copper"],  # 橙色 - 第三个系列
    COLORS["positive"],  # 绿色  - 第四个系列
    COLORS["negative"],  # 红色    - 第五个系列（有特定含义，慎用）
    COLORS["recede"],  # 浅石板灰 - 第六个系列（仅在系列数 >=6 时使用）
]
GRAY_CYCLER = ["#000000", "#808080", "#404040", "#a8a8a8", "#666666", "#c8c8c8"]
LINESTYLE_CYCLER = ["-", "--", ":", "-.", "-", "--"]
MARKER_CYCLER = ["o", "s", "^", "D", "v", "P"]

# =============================================================================
# Matplotlib 样式配置
# =============================================================================

_BASE_STYLE = {
    # 图形
    "figure.dpi": 100,
    "figure.figsize": (10, 6),
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    # 坐标区
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.labelpad": 8,
    # 网格
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linewidth": 0.5,
    # 刻度
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.major.pad": 4,
    "ytick.major.pad": 4,
    # 线条
    "lines.linewidth": 2,
    "lines.markersize": 6,
    # 图例
    "legend.frameon": False,
    "legend.fontsize": 10,
    # 字体（优先使用 DM Sans，备用字体为系统无衬线字体）
    "font.family": ["sans-serif"],
    "font.sans-serif": ["DM Sans", "DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
}

ML4T_LIGHT_STYLE = {
    **_BASE_STYLE,
    "figure.facecolor": COLORS["bg_light"],
    "axes.facecolor": "white",
    "axes.edgecolor": COLORS["silver_muted"],
    "axes.labelcolor": COLORS["neutral"],
    "axes.titlecolor": COLORS["blue"],
    "xtick.color": COLORS["neutral"],
    "ytick.color": COLORS["neutral"],
    "grid.color": COLORS["silver_muted"],
    "text.color": COLORS["neutral"],
}

ML4T_DARK_STYLE = {
    **_BASE_STYLE,
    "figure.facecolor": COLORS["bg_dark"],
    "axes.facecolor": COLORS["blue_light"],
    "axes.edgecolor": COLORS["slate"],
    "axes.labelcolor": COLORS["silver"],
    "axes.titlecolor": COLORS["silver"],
    "xtick.color": COLORS["silver_muted"],
    "ytick.color": COLORS["silver_muted"],
    "grid.color": COLORS["slate"],
    "text.color": COLORS["silver"],
}

# =============================================================================
# 应用样式
# =============================================================================


def apply_ml4t_style(mode: Literal["light", "dark"] = "light") -> None:
    # 中文说明
    # 将 ML4T 样式同时应用于 Matplotlib 和 Plotly。
    #
    # 参数：
    #     mode: 'light'（默认）使用白色背景，'dark' 使用蓝色背景
    """Apply ML4T style to both Matplotlib and Plotly.

    Args:
        mode: 'light' (default) for white backgrounds, 'dark' for blue backgrounds
    """
    if mode == "light":
        plt.rcParams.update(ML4T_LIGHT_STYLE)
    else:
        plt.rcParams.update(ML4T_DARK_STYLE)

    # 若 Plotly 可用，则应用其模板
    import contextlib

    with contextlib.suppress(ImportError):
        _register_plotly_template()


# =============================================================================
# 调色板辅助函数
# =============================================================================


def ml4t_palette(n: int = 5, categorical: bool = False) -> list[str]:
    # 中文说明
    # 返回 ML4T 调色板中的颜色。
    #
    # 参数：
    #     n: 返回的颜色数（最多 5 种）
    #     categorical: 为 True 时，返回易于区分各类别的颜色。
    #                 为 False 时，返回适合有序数据的蓝色渐变色阶。
    #
    # 返回值：
    #     十六进制颜色字符串列表
    """Return colors from the ML4T palette.

    Args:
        n: Number of colors to return (max 5)
        categorical: If True, returns distinct colors for categories.
                    If False, returns blue gradient for sequential data.

    Returns:
        List of hex color strings
    """
    if categorical:
        # 取颜色循环的前五项，这样 notebook 中推荐使用的分类配色函数
        # 就会与图形默认使用的颜色循环保持一致。此列表原先
        # 将 `slate` 排在第三位，因此仅绘制三个类别，就有两个呈藏青色。
        # 第五位的 `silver_muted` 为 #e8e8e6，在页面上几乎看不见。
        colors = list(COLOR_CYCLER[:5])
    else:
        colors = [
            COLORS["blue"],
            COLORS["slate"],
            COLORS["blue_light"],
            COLORS["silver_muted"],
            COLORS["silver"],
        ]
    return colors[:n]


def ml4t_diverging() -> list[str]:
    # 中文说明
    # 返回发散型调色板（从负值到正值）。
    #
    # 适用于零点有实际意义的数据（如收益率、相关系数）。
    #
    # 返回值：
    #     含 3 种颜色的列表：[负值色, 中性色, 正值色]
    """Return diverging palette (negative to positive).

    Use for data with meaningful zero point (e.g., returns, correlations).

    Returns:
        List of 3 colors: [negative, neutral, positive]
    """
    return [COLORS["negative"], COLORS["silver_muted"], COLORS["positive"]]


# =============================================================================
# 图表辅助函数
# =============================================================================


def annotate_peak(ax: Axes, x: object, y: object, label: str, offset: tuple = (10, 10)) -> None:
    # 中文说明
    # 使用 ML4T 样式标注峰值或谷值。
    #
    # 参数：
    #     ax: matplotlib 坐标区
    #     x, y: 该点的坐标
    #     label: 文本标签
    #     offset: (x, y) 偏移量，单位为磅
    """Annotate a peak/trough with ML4T styling.

    Args:
        ax: matplotlib axes
        x, y: Coordinates of the point
        label: Text label
        offset: (x, y) offset in points
    """
    ax.annotate(
        label,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=9,
        color=COLORS["neutral"],
        arrowprops={
            "arrowstyle": "->",
            "color": COLORS["amber"],
            "connectionstyle": "arc3,rad=0.2",
        },
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": COLORS["silver"],
            "edgecolor": COLORS["silver_muted"],
        },
    )


def add_regime_shading(ax: Axes, periods: list[tuple], label: str = "Crisis") -> None:
    # 中文说明
    # 在时间序列图上用阴影标出特定市场状态的时段。
    #
    # 参数：
    #     ax: matplotlib 坐标区
    #     periods: (start, end) 元组列表，指定各个市场状态时段的起止位置
    #     label: 图例标签
    """Add regime shading to a time series plot.

    Args:
        ax: matplotlib axes
        periods: List of (start, end) tuples defining regime periods
        label: Label for legend
    """
    for i, (start, end) in enumerate(periods):
        ax.axvspan(
            start,
            end,
            alpha=0.15,
            color=COLORS["amber"],
            label=label if i == 0 else None,
        )


def format_pct_axis(ax: Axes, axis: Literal["x", "y", "both"] = "y") -> None:
    # 中文说明
    # 使用 ML4T 样式将坐标轴刻度显示为百分比。
    #
    # 参数：
    #     ax: matplotlib 坐标区
    #     axis: 要设置格式的坐标轴（'x'、'y' 或 'both'）
    """Format axis as percentage with ML4T styling.

    Args:
        ax: matplotlib axes
        axis: Which axis to format ('x', 'y', or 'both')
    """
    from matplotlib.ticker import PercentFormatter

    formatter = PercentFormatter(xmax=1, decimals=0)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)


SUBTITLE_SIZE = 9


def _wrap_text_to_axes(ax: Axes, text: object, minimum: int = 24) -> int:
    # 中文说明
    # 按需将 *text* 分行，使每行文字都能容纳在坐标区宽度内。
    #
    # 返回新增的行数，以便调用方在布局时为这些行预留空间。
    #
    # 换行位置根据实际绘制的文字宽度确定，无需按每英寸的字符数估算。
    # 渲染宽度与坐标区宽度的比值能直接反映一行可容纳多大比例的字符串，
    # 无论实际使用哪种字体、字号和 DPI，这一关系都成立。
    # 由于该比值反映的是整个字符串的平均情况，
    # 某一行如果恰好包含一连串特别宽的字符，仍可能略微超宽。
    # 第二遍会测量换行后的文字，再将超宽部分收回到宽度限制内。
    """Break *text* onto as many lines as it takes to fit the axes' width.

    Returns the number of lines added, which the caller pays for in layout.

    The break points come from measuring the drawn text rather than from a
    characters-per-inch estimate: the ratio of the rendered width to the axes' width
    says directly how much of the string fits on one line, and it holds for whatever
    font, size and DPI are actually in force. That ratio is an average over the
    string, so a line that draws a run of unusually wide characters can still come
    out slightly over; the second pass measures the wrapped text and takes it back.
    """
    figure = ax.figure
    if figure is None or figure.canvas is None:
        return 0
    # 只获取渲染器，无需绘图。`matplotlibrc` 为仓库中的每张图
    # 启用了约束布局。如果在这里绘图，布局引擎就会在调用方
    # 添加图例或调用 `tight_layout` 之前运行。对于小图，
    # 这会把坐标区挤到一起，并在 notebook 自身的输出中产生警告。
    # 测量只需要渲染器。
    renderer = getattr(figure.canvas, "get_renderer", None)
    if renderer is None:
        return 0
    renderer = renderer()
    axes_box = ax.get_window_extent(renderer)
    # 副标题应放在坐标区宽度内。它的宽度也不能超过从副标题左边缘
    # 到整张图右边缘的可用空间，否则 `bbox="tight"` 会加宽画布。
    # 调用方随后会运行 `tight_layout`，
    # 将坐标区的左边缘右移，为刻度标签腾出空间，
    # 因此计算第二个宽度上限时要为这次移动留出余量。
    limit = min(axes_box.width, (figure.bbox.x1 - axes_box.x0) * 0.92)
    if limit <= 0:
        return 0
    # 对多行 Text 调用 `get_window_extent` 会返回包住所有行的边界框，
    # 因此其宽度就是最宽一行的宽度，需要确保这一行放得下。
    for _ in range(2):
        drawn = text.get_window_extent(renderer)
        if drawn.width <= limit:
            break
        longest = max(text.get_text().split("\n"), key=len)
        per_char = drawn.width / max(len(longest), 1)
        # `fill` 会将输入视为一个段落，合并上一遍插入的换行符，
        # 因此每一遍都会对整个副标题重新分行，
        # 而不会在上次分行的基础上逐行折行。
        text.set_text(textwrap.fill(text.get_text(), max(minimum, int(limit / per_char))))
    return text.get_text().count("\n")


def add_message_title(
    ax: Axes,
    message: str,
    subtitle: str | None = None,
    source: str | None = None,
) -> None:
    # 中文说明
    # 添加左对齐的描述性标题，可附副标题和来源说明。
    #
    # `message` 只描述图中展示的量、实体及其所在的坐标轴
    # （如“分类误差指标”），到此为止。标题不解读图表。
    # 解读写在图表前后的 Markdown 正文中，读者可以就此展开讨论，
    # 修改解读也无需重新运行代码。这条规则定于 2026-09-09，参数名在此之前就已沿用。
    # `subtitle` 补充标题省略的限定信息（指标、研究范围、
    # 频率、时段）。`source` 是左下角的小字说明。图中不加图号，
    # 出版社会另配图注。
    """Left-aligned descriptive title, optional subtitle + source note.

    `message` describes what the figure shows - the quantity, the entities and the axis
    they sit on ("Classification error metrics"), and then stops. It does not interpret;
    the interpretation goes in the markdown around the figure, where a reader can argue
    with it and where correcting it costs no re-run. Ruled 2026-09-09; the parameter name
    predates the rule. `subtitle` carries the qualifier the title omits (metric, universe,
    frequency, period); `source` is a small bottom-left note. No figure number — the
    publisher captions separately.
    """
    extra_lines = 0
    if subtitle:
        note = ax.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=SUBTITLE_SIZE,
            color=COLORS["neutral"],
        )
        # 过去，副标题只有一行，固定在坐标区左边缘，从未将其宽度
        # 与坐标区宽度比较，而这里的每张图保存时都使用
        # `savefig.bbox="tight"`。因此，副标题比坐标区宽时，既不会溢出，
        # 也不会换行，保存时画布反而会加宽，以容纳整行文字。
        # 结果绘图区只占画布左侧四分之一，剩余部分横贯着一行灰色文字，
        # 看起来像是渲染出了错，很难看出只是副标题太长。
        # us_firm_characteristics/03 的六张图中，一次运行就有三张遇到这个问题，
        # 却没有任何警告。在这里统一处理换行就能消除这类问题：
        # 调用方不会再触发它，也不必根据自己无法得知的
        # 坐标区宽度来计算字符数。
        extra_lines = _wrap_text_to_axes(ax, note)
    ax.set_title(
        message,
        loc="left",
        color=COLORS["blue"],
        fontweight="semibold",
        # 副标题位于标题的留白区域内，底部位置固定，因此
        # 每多折出一行，文字就会向上朝标题延伸。`tight_layout` 会保留
        # 标题的留白，因此在这里把新增行的高度计入留白，
        # 就能防止图中其他内容与这些文字重叠。
        pad=(15 + extra_lines * (SUBTITLE_SIZE + 2)) if subtitle else 8,
    )
    if source:
        # `figure.text` 创建的图形元素不参与布局，约束布局没有为它预留空间，
        # 因此在 18_transaction_costs/01_cost_taxonomy 的全部四张图中，来源说明都盖住了
        # x 轴标签和旋转的刻度标签。`supxlabel` 参与布局，
        # 布局引擎会为它留出空间，`x`/`ha` 则使它保持在左下角。
        ax.figure.supxlabel(source, x=0.01, ha="left", fontsize=8, color=COLORS["neutral"])


def show_with_alt(fig: object, alt: str) -> None:
    # 中文说明
    # 渲染 *fig*，附上供屏幕阅读器使用的替代文本，然后关闭图形。
    #
    # `plt.show()` 生成的 `<img>` 没有替代文本，nbconvert 会为此发出警告，
    # 屏幕阅读器也无法描述图像。替代文本应当用一句话说明
    # 图表展示了什么，避免重复标题。
    """Render *fig* carrying alt text for screen readers, then close it.

    `plt.show()` emits an `<img>` with no alternative text, which nbconvert warns
    about and a screen reader cannot describe. The alt text is a sentence saying
    what the chart shows, not a repeat of the title.
    """
    from IPython.display import display

    display(fig, metadata={"image/png": {"alt": alt}})
    plt.close(fig)


def show_plotly_with_alt(fig: object, alt: str) -> None:
    # 中文说明
    # 渲染 Plotly 图形 *fig*，并附上供屏幕阅读器使用的替代文本。
    #
    # `fig.show()` 和 `display(fig, metadata=...)` 都无法附上替代文本。Plotly 会通过
    # `_repr_mimebundle_` 返回自己的元数据，IPython 又会优先采用这份元数据，
    # 因此调用方提供的替代文本会被悄然丢弃，页面上 PNG 的描述便成了
    # “未提供此图像的描述”。直接发布整个数据包，
    # 才能将替代文本一并传到页面上。
    #
    # 替代文本应当用一句话说明图表展示了什么，避免重复标题。
    #
    # `_repr_mimebundle_` 通过 kaleido 渲染 PNG，kaleido 会驱动一个无头浏览器。
    # 如果浏览器关闭耗时超过三秒（机器负载较高时就会如此），
    # choreographer 会以 WARNING 级别记录“正在强制终止浏览器。”，
    # papermill 则会把这条消息作为 stderr 流写入已执行的 notebook，显示在
    # 正确渲染的图形旁边。这条消息只说明浏览器如何退出，与图形本身无关，
    # 所以这里统一调高日志级别，省去在每个调用此函数的 notebook 中分别设置的麻烦。
    # 同一日志记录器仍会输出错误。
    """Render a Plotly *fig* carrying alt text for screen readers.

    Neither `fig.show()` nor `display(fig, metadata=...)` attaches it. Plotly returns
    its own metadata from `_repr_mimebundle_`, and IPython uses that in preference to
    a caller's, so the alt is silently dropped and the PNG reaches the page described
    as "No description has been provided for this image". Publishing the bundle
    directly is what carries it through.

    The alt text is a sentence saying what the chart shows, not a repeat of the title.

    `_repr_mimebundle_` renders the PNG through kaleido, which drives a headless browser.
    When that browser takes longer than three seconds to shut down - which it does on a
    loaded machine - choreographer logs "Resorting to unclean kill browser." at WARNING,
    and papermill writes it into the executed notebook as a stderr stream beside a figure
    that rendered correctly. It reports how the browser exited, not anything about the
    figure, so the logger is quieted here rather than in each of the notebooks that call
    this. Errors from the same logger still come through.
    """
    import logging

    from IPython.display import publish_display_data

    logging.getLogger("choreographer").setLevel(logging.ERROR)

    bundle = fig._repr_mimebundle_()
    data, metadata = bundle if isinstance(bundle, tuple) else (bundle, {})
    publish_display_data(data=data, metadata={**metadata, "image/png": {"alt": alt}})


def label_line_ends(ax: Axes, xpad_points: int = 4, expand_right: float = 0.10) -> None:
    # 中文说明
    # 在每条带标签的线的最后一个有限值点直接标注标签，以此代替图例。
    #
    # 系列数 <=5 时，优先使用这种方式。函数会扩展右侧留白以容纳标签。
    # 不要再调用 ``ax.legend()``。每个标签都沿用对应线条的颜色，
    # 灰度图中也能清楚辨认（位置与颜色共同标识系列，无需查找图例）。
    """Direct-label each labeled line at its last finite point; use instead of a legend.

    Preferred over a legend for <=5 series. Expands the right margin to fit labels.
    Do not also call ``ax.legend()``. Each label inherits its line's color, so the chart
    stays legible in grayscale (position + color, no legend lookup).
    """
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 + (x1 - x0) * expand_right)
    for line in ax.get_lines():
        label = line.get_label()
        if not label or label.startswith("_"):
            continue
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if not m.any():
            continue
        ax.annotate(
            label,
            xy=(x[m][-1], y[m][-1]),
            xytext=(xpad_points, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=line.get_color(),
            fontsize=9,
            annotation_clip=False,
        )


def zero_line(ax: Axes, at: float = 0.0, axis: Literal["x", "y"] = "y") -> None:
    # 中文说明
    # 在数据后方绘制一条中性色细参考线（零值、基准值=1.0、均值或阈值）。
    """Thin neutral reference line (zero, benchmark=1.0, mean, threshold) behind the data."""
    draw = ax.axhline if axis == "y" else ax.axvline
    draw(at, color=COLORS["neutral"], linewidth=0.8, linestyle="--", zorder=0.5)


def upper_triangle_mask(corr: object) -> np.ndarray:
    # 中文说明
    # 布尔掩码，用于隐藏对称矩阵中信息重复的上三角部分。
    #
    # 相关矩阵或协方差矩阵热力图的用法：``sns.heatmap(corr, mask=upper_triangle_mask(corr),
    # vmin=-1, vmax=1, center=0, cmap=...)``。
    """Boolean mask hiding the redundant upper triangle of a symmetric matrix.

    For correlation/covariance heatmaps: ``sns.heatmap(corr, mask=upper_triangle_mask(corr),
    vmin=-1, vmax=1, center=0, cmap=...)``.
    """
    return np.triu(np.ones_like(np.asarray(corr), dtype=bool), k=1)


# Plotly 多子图图形的标准子图标题字号。Plotly 将
# subplot_titles 写成字号明确设为 16 的注解，而显式设置
# 优先于模板的 annotationdefaults，因此在模板中无法调小字号。
# 结果是子图标题用 16pt，比 14pt 的全图标题还醒目。
# 可按需调用辅助函数 style_subplot_titles() 恢复字号层级：
# 全图标题 14 > 子图标题 13 > 正文 11。
SUBPLOT_TITLE_SIZE = 13


# Plotly 为每个子图标题注解指定的字号。它是下文匹配条件的一部分，
# 因此如果默认字号发生变化，辅助函数就会匹配不到任何注解，
# 从而避免误匹配。
# 如果该值变动，test_style_subplot_titles_restyles_panel_labels 会首先失败。
_PLOTLY_SUBPLOT_TITLE_SIZE = 16


def _is_subplot_title(annotation: object) -> bool:
    # 中文说明
    # 匹配 ``make_subplots`` 为 ``subplot_titles`` 创建的注解。
    #
    # 在 Plotly 创建的元素中，只有子图标题同时具有这六项属性：
    # 不带箭头，两个轴都以画布为参照，水平居中，
    # 底部锚定，字号为 16。通过 ``add_annotation`` 添加的图注或来源说明
    # 通常至少有一项属性不同，最常见的是字号，
    # 因为手动添加注解时通常不会选 16。
    #
    # 如果调用 ``add_annotation`` 时恰好把六项属性都设得完全相同，
    # 该注解就无法与子图标题区分，其样式也会随之调整。图形中没有记录
    # 哪些注解由 Plotly 自动创建，因此无法单独识别这种情况。
    # 只要改用其他字号或锚点，就能避免被选中。
    """Match the annotations ``make_subplots`` creates for ``subplot_titles``.

    Plotly stamps all six of these properties on a subplot title and on nothing
    else it creates: arrowless, referenced to the paper in both axes, centered
    horizontally, anchored at the bottom, and sized 16. A caption or source note
    added with ``add_annotation`` normally differs in at least one - most often
    the size, since 16 is not a size hand-written annotations pick.

    An ``add_annotation`` call that happens to set all six identically is
    indistinguishable from a panel label and will be restyled. Nothing in the
    figure records which annotations Plotly authored, so that case cannot be
    separated; it just needs a different size or anchor to opt out.
    """
    return (
        getattr(annotation, "showarrow", None) is False
        and getattr(annotation, "xref", None) == "paper"
        and getattr(annotation, "yref", None) == "paper"
        and getattr(annotation, "xanchor", None) == "center"
        and getattr(annotation, "yanchor", None) == "bottom"
        and getattr(getattr(annotation, "font", None), "size", None) == _PLOTLY_SUBPLOT_TITLE_SIZE
    )


def style_subplot_titles(fig: object, size: int = SUBPLOT_TITLE_SIZE) -> object:
    # 中文说明
    # 使 ``make_subplots`` 的子图标题字号小于全图标题。
    #
    # Plotly 将子图标题注解的字号固定为 16pt，比正文以及
    # 模板设定的 14pt 全图标题都大。构建多子图图形后，
    # 可这样调用本函数::
    #
    #     fig = make_subplots(rows=2, cols=2, subplot_titles=[...])
    #     ...
    #     style_subplot_titles(fig)
    #
    # 只有子图标题会调整样式，``add_annotation`` 添加的标注保留各自的字体，
    # 因此在构建图形的任何阶段调用都是安全的。样式调整也只生效一次：
    # 调整后的标题不再使用 Plotly 的 16pt 字号，
    # 因而不会再被选择器匹配。即使换一个 ``size`` 再次调用，
    # 也不会再次调整样式。
    #
    # 返回图形，以便链式调用。
    """Bring ``make_subplots`` panel labels under the figure title.

    Plotly hardcodes 16pt on subplot-title annotations, which outranks both the
    body text and the 14pt figure title the template sets. Call this after
    building a subplot figure::

        fig = make_subplots(rows=2, cols=2, subplot_titles=[...])
        ...
        style_subplot_titles(fig)

    Only the panel labels are restyled - ``add_annotation`` callouts keep their
    own font, so the call is safe at any point in figure construction. It also
    applies once: a restyled label no longer carries Plotly's 16pt and so falls
    out of the selector, which makes a second call at a different ``size`` a
    no-op rather than a second restyle.

    Returns the figure so it can be chained.
    """
    fig.update_annotations(  # type: ignore[attr-defined]
        font={"size": size, "color": COLORS["slate"]},
        selector=_is_subplot_title,
    )
    return fig


# =============================================================================
# Plotly 模板（可选，仅在安装了 Plotly 时使用）
# =============================================================================


def _register_plotly_template() -> None:
    # 中文说明
    # 在 Plotly 中注册 ML4T 模板。
    """Register the ML4T template with Plotly."""
    import plotly.graph_objects as go
    import plotly.io as pio

    template = go.layout.Template(
        layout=go.Layout(
            font=dict(
                family="DM Sans, DejaVu Sans, sans-serif",
                size=11,
                color=COLORS["neutral"],
            ),
            paper_bgcolor=COLORS["bg_light"],
            plot_bgcolor="white",
            title=dict(
                font=dict(size=14, color=COLORS["blue"]),
                x=0.5,
                xanchor="center",
            ),
            xaxis=dict(
                gridcolor=COLORS["silver_muted"],
                linecolor=COLORS["silver_muted"],
                tickfont=dict(size=10),
                title=dict(font=dict(size=11)),
                showgrid=True,
                gridwidth=0.5,
            ),
            yaxis=dict(
                gridcolor=COLORS["silver_muted"],
                linecolor=COLORS["silver_muted"],
                tickfont=dict(size=10),
                title=dict(font=dict(size=11)),
                showgrid=True,
                gridwidth=0.5,
            ),
            # 直接取自列表本身，不另行维护副本。此处原先将 `slate` 排在第三位，因此使用默认设置的
            # `go.Figure` 只要有三个数据系列，就有两个会画成藏青色。这和 Matplotlib
            # 颜色循环的问题相同，却少一个系列就会出现。从同一列表生成配色，
            # 就能避免两者再次出现差异。
            colorway=list(COLOR_CYCLER),
            legend=dict(
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor=COLORS["silver_muted"],
                borderwidth=1,
                font=dict(size=10),
            ),
            hoverlabel=dict(
                bgcolor="white",
                font_size=11,
                font_family="DM Sans, DejaVu Sans, sans-serif",
            ),
        )
    )
    pio.templates["ml4t"] = template
    # 将它设为默认模板，使每张 Plotly 图都继承 ML4T 的字体、
    # 背景、网格线和配色序列。这样调色板便会在整个仓库生效，
    # 无需在每个 notebook 中单独启用（matplotlib 通过
    # matplotlibrc 实现这一点，这里是 Plotly 的对应做法）。
    pio.templates.default = "ml4t"


# 导入时自动注册 Plotly 模板
_register_plotly_template()
HAS_PLOTLY = True


# =============================================================================
# 出版用图样式 — MIT Press，双版本（灰度印刷版 + 彩色网页版）
# =============================================================================
# 供 `~/ml4t/book/<ch>/figures/scripts/generate_figure_*.py` 使用。
# notebook 也可调用 `apply_book_style()` 绘制相同样式的图形。
#
# 两个版本使用相同的数据和脚本：
# - "print"：优先考虑灰度显示，按含义选择填充色，搭配不同线型。PNG 保存在顶层目录。
# - "color"：在此基础上应用 ML4T 调色板。保存在 `color/` 子目录。
# 以灰度版为准：即使没有颜色，数据也必须清晰可辨。

# 按用途命名的灰度填充色，命名与 `visualization-style/SKILL.md` 一致。
# 使用时按用途选择，不要按十六进制色值选择。印刷版将各用途映射到不同灰度，
# 彩色版则映射到 ML4T 调色板中的颜色。
GRAY_FILLS = {
    "primary": "#000000",  # 标题、主要数据系列、重点强调的内容
    "secondary": "#808080",  # 第二个系列 — 在 #404040 的基础上调浅，以提高印刷对比度
    "tertiary": "#c8c8c8",  # 第三个系列、辅助元素
    "quaternary": "#e8e8e8",  # 仅用于第四个系列 — 确保灰度下各系列仍可区分
    "muted": "#a8a8a8",  # 需要弱化的元素、比较基线
    "border": "#666666",  # 连接线、轴线（数据一侧）
    "highlight": "#d9d9d9",  # ~85% 白 — 强调带的填充色
    "container": "#f2f2f2",  # ~95% 白 — 阶段容器的填充色
    "foundation": "#b3b3b3",  # ~70% 白 — 基础层的填充色
    "canvas": "#ffffff",  # 页面背景
}

COLOR_FILLS = {
    "primary": COLORS["blue"],  # #0a1628 藏青色 — 主要系列
    "secondary": COLORS["amber"],  # #D4A84B 琥珀色 — 次要系列
    "tertiary": COLORS["copper"],  # #C87533 铜色 — 第三个系列（与藏青色明显区分）
    "quaternary": COLORS["slate"],  # #1a2d4a 中蓝色 — 仅用于第四个系列
    "muted": COLORS["silver_muted"],  # #e8e8e6
    "border": COLORS["neutral"],  # #334155
    "highlight": COLORS["amber_light"],
    "container": COLORS["bg_light"],
    "foundation": COLORS["silver"],
    "canvas": "#ffffff",
}


# =============================================================================
# 标准图形尺寸（Packt 插图宽度 = 5.833"）
# =============================================================================
# 宽度固定为 5.833"，即 Packt 书稿模板使用的插图排版宽度。
# 高度按布局选择，以便各子图保持适当比例，
# 避免占用过多页面纵向空间。请在绘图脚本中使用这些尺寸，
# 不要为每张图临时指定 figsize 元组。
PAGE_WIDTH = 5.833  # Packt 排版时的插图宽度，单位为英寸

FIGSIZE = {
    "single_wide": (PAGE_WIDTH, 2.6),  # 短时间序列、对比图
    "single": (PAGE_WIDTH, 3.4),  # 默认单面板（~1.7:1）
    "single_tall": (PAGE_WIDTH, 4.0),  # 细节较多的单面板
    "dual_h": (PAGE_WIDTH, 2.6),  # 两个面板左右并排
    "dual_h_tall": (PAGE_WIDTH, 3.2),  # 两个较高的面板左右并排
    "dual_v": (PAGE_WIDTH, 5.0),  # 两个面板上下排列
    "triple_h": (PAGE_WIDTH, 2.2),  # 三个面板左右并排，高度较小
    "triple_h_tall": (PAGE_WIDTH, 3.0),  # 三个面板左右并排，适合展示细节
    "grid_2x2": (PAGE_WIDTH, 4.0),  # 2 行 × 2 列，坐标轴简单
    "grid_2x3": (PAGE_WIDTH, 3.5),  # 2 行 × 3 列
    "grid_3x2": (PAGE_WIDTH, 5.5),  # 3 行 × 2 列（网格接近方形）
    "dashboard_2x2": (PAGE_WIDTH, 5.5),  # 2×2，带日期轴 / 旋转标签
    "dashboard_2x3": (PAGE_WIDTH, 4.5),  # 2×3，带日期轴 / 旋转标签
}


_BOOK_BASE_STYLE = {
    # 与仓库根目录的 matplotlibrc 保持同步。默认运行时
    # 都会自动应用 matplotlibrc。书中插图的生成脚本
    # 通过 ``apply_book_style()`` 在印刷版和彩色版之间切换时，
    # 会显式应用此字典来覆盖默认设置。
    "figure.dpi": 100,
    "figure.figsize": FIGSIZE["single"],
    "figure.facecolor": COLORS["bg_light"],
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "savefig.facecolor": COLORS["bg_light"],
    "axes.facecolor": COLORS["bg_light"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.labelsize": 9,
    "axes.labelpad": 4,
    "axes.linewidth": 0.75,
    "axes.grid": False,
    "axes.axisbelow": True,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    "grid.linestyle": "--",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.handlelength": 2.0,
    "font.family": ["sans-serif"],
    "font.sans-serif": ["Source Sans 3", "DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9,
    "image.cmap": "cividis",
}


def _cycler(colors: list[str], linestyles: list[str] | None = None):
    # 中文说明
    # 根据颜色和可选线型构建 prop_cycle。在函数内导入依赖，
    # 以降低加载模块时的开销。
    """Build a prop_cycle from colors + optional linestyles. Local import keeps
    the module top-level cheap."""
    from cycler import cycler as cy

    cyc = cy(color=colors)
    if linestyles is not None:
        cyc = cyc + cy(linestyle=linestyles[: len(colors)])
    return cyc


BOOK_PRINT_STYLE = {
    # 印刷版用于白纸印刷的图书，因此将暖奶油色背景
    # 还原为纯白色。
    **_BOOK_BASE_STYLE,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#000000",
    "axes.titlecolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "grid.color": "#cccccc",
    "text.color": "#000000",
}

BOOK_COLOR_STYLE = {
    # 彩色版用于网页、README 和 Google Drive，与网站的
    # 暖奶油色 bg_light 背景一致。
    **_BOOK_BASE_STYLE,
    "axes.edgecolor": COLORS["neutral"],
    "axes.labelcolor": COLORS["neutral"],
    "axes.titlecolor": COLORS["neutral"],
    "xtick.color": COLORS["neutral"],
    "ytick.color": COLORS["neutral"],
    "grid.color": COLORS["silver_muted"],
    "text.color": COLORS["neutral"],
}


def apply_book_style(mode: Literal["print", "color"] = "print") -> None:
    # 中文说明
    # 为书中插图的生成脚本设置 rcParams。
    #
    # 在脚本开始时调用一次（或在循环生成两个版本时，每次渲染前调用）。
    # 在 ``print`` 模式下，将 prop_cycle 设为灰度配色并搭配不同线型，
    # 在 ``color`` 模式下则使用 ML4T 调色板。
    """Set rcParams for a book-figure generation script.

    Call once at script start (or before each render in a dual-track loop).
    Resolves the prop_cycle to grayscale (with linestyle variation) for
    ``print`` and to the ML4T color palette for ``color``.
    """
    style = BOOK_PRINT_STYLE if mode == "print" else BOOK_COLOR_STYLE
    plt.rcParams.update(style)
    if mode == "print":
        plt.rcParams["axes.prop_cycle"] = _cycler(GRAY_CYCLER, LINESTYLE_CYCLER)
    else:
        plt.rcParams["axes.prop_cycle"] = _cycler(COLOR_CYCLER)


def save_dual(
    make_fig,
    output_basename: str,
    output_dir: str | Path,
    dpi: int = 300,
) -> tuple[Path, Path]:
    # 中文说明
    # 渲染并保存出版用图的两个版本。
    #
    # 调用 ``make_fig(palette, mode)`` 两次，一次使用 ``GRAY_FILLS`` /
    # ``"print"``，另一次使用 ``COLOR_FILLS`` / ``"color"``。印刷版 PNG
    # 保存到 ``output_dir/{basename}.png``（顶层目录中的默认灰度图）。
    # 彩色版 PNG 保存到 ``output_dir/color/{basename}_color.png``。
    #
    # 参数：
    #     make_fig: 可调用对象，签名为 ``(palette: dict, mode: str) -> matplotlib.Figure``。
    #         每次调用都必须从头构建图形，由调用方负责关闭。
    #     output_basename: 例如 ``"figure_2_2_survivorship_bias"``。不含扩展名。
    #     output_dir: 章节的 ``figures/`` 目录。
    #     dpi: PNG 分辨率（默认值为 300）。
    #
    # 返回值：
    #     (print_path, color_path) — 两者均为绝对路径。
    """Render and save both tracks of a publication figure.

    ``make_fig(palette, mode)`` is called twice — once with ``GRAY_FILLS`` /
    ``"print"`` and once with ``COLOR_FILLS`` / ``"color"``. The print PNG
    lands at ``output_dir/{basename}.png`` (top-level grayscale default).
    The color PNG lands at ``output_dir/color/{basename}_color.png``.

    Args:
        make_fig: Callable ``(palette: dict, mode: str) -> matplotlib.Figure``.
            Must build the figure from scratch each call — the caller closes it.
        output_basename: e.g. ``"figure_2_2_survivorship_bias"``. No extension.
        output_dir: chapter ``figures/`` directory.
        dpi: PNG resolution (default 300).

    Returns:
        (print_path, color_path) — both absolute.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    color_dir = output_dir / "color"
    color_dir.mkdir(parents=True, exist_ok=True)

    # 先生成印刷版，以此为标准输出。
    apply_book_style("print")
    fig = make_fig(GRAY_FILLS, "print")
    print_path = output_dir / f"{output_basename}.png"
    fig.savefig(print_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 彩色版。
    apply_book_style("color")
    fig = make_fig(COLOR_FILLS, "color")
    color_path = color_dir / f"{output_basename}_color.png"
    fig.savefig(color_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return print_path, color_path


# =============================================================================
# 本书专用函数（旧版）
# =============================================================================

# 已弃用：现在通过仓库根目录中的 matplotlibrc 自动应用样式。
ML4T_STYLE = Path(__file__).parent.parent / "matplotlibrc"


def save_figure(
    fig,
    name: str,
    chapter: str | None = None,
    formats: list[str] | None = None,
    dpi: int = 150,
) -> None:
    # 中文说明
    # 按 ML4T 约定保存图形。
    #
    # 参数:
    #     fig: matplotlib 图形对象
    #     name: 文件名（不含扩展名）
    #     chapter: 可选的章节目录（例如 "06_alpha_factor_engineering"）
    #     formats: 保存格式列表（默认值：['png', 'pdf']）
    #     dpi: 栅格图像格式的分辨率（默认值：150）
    """Save figure with ML4T conventions.

    Args:
        fig: matplotlib figure object
        name: Base filename (without extension)
        chapter: Optional chapter directory (e.g., "06_alpha_factor_engineering")
        formats: List of formats to save (default: ['png', 'pdf'])
        dpi: Resolution for raster formats (default: 150)
    """
    formats = formats or ["png", "pdf"]

    if chapter:
        repo_root = Path(__file__).parent.parent
        output_dir = repo_root / chapter / "visualizations"
    else:
        output_dir = Path(".")

    output_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        output_path = output_dir / f"{name}.{fmt}"
        fig.savefig(output_path, format=fmt, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {output_path}")


def plot_fidelity_comparison(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    title: str = "Real vs Synthetic Distribution",
    n_samples: int = 1000,
    figsize: tuple = (12, 5),
    flatten_method: str = "mean",
    random_state: int = 42,
) -> plt.Figure:
    # 中文说明
    # 使用 PCA 和 t-SNE 绘制标准化的保真度对比图。
    #
    # 为便于在灰度显示下区分两类数据，采用以下标记：
    # - 真实数据：深色圆形（实心）
    # - 合成数据：琥珀色 X 形标记（无填充）
    #
    # 参数:
    #     real_data: 真实序列。可采用以下形状：
    #         - (n_samples, seq_len, n_features): 3 维时间序列
    #         - (n_samples, n_features): 2 维表格数据
    #     synthetic_data: 合成序列，形状与 real_data 相同
    #     title: 图标题
    #     n_samples: 用于可视化的样本数（样本多于此数时进行抽样）
    #     figsize: 图形尺寸（宽度，高度）
    #     flatten_method: 将 3 维数据展平为 2 维的方法：
    #         - "mean": 沿时间维度取平均值（默认）
    #         - "last": 仅使用最后一个时间步
    #         - "flatten": 拼接所有时间步的数据（得到高维特征）
    #     random_state: 用于复现结果的随机种子
    #
    # 返回值:
    #     matplotlib Figure 对象
    """Create standardized fidelity comparison plot using PCA and t-SNE.

    Designed for grayscale compatibility:
    - Real data: dark circles (filled)
    - Synthetic data: amber X markers (open)

    Args:
        real_data: Real sequences. Shape can be:
            - (n_samples, seq_len, n_features): 3D time series
            - (n_samples, n_features): 2D tabular
        synthetic_data: Synthetic sequences, same shape as real_data
        title: Plot title
        n_samples: Number of samples to visualize (subsampled if larger)
        figsize: Figure size (width, height)
        flatten_method: How to flatten 3D data to 2D:
            - "mean": Average across time dimension (default)
            - "last": Use last timestep only
            - "flatten": Concatenate all timesteps (high-dim)
        random_state: Random seed for reproducibility

    Returns:
        matplotlib Figure object
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    np.random.seed(random_state)

    # 分别处理 3 维时间序列数据和 2 维表格数据
    if real_data.ndim == 3:
        if flatten_method == "mean":
            real_flat = real_data.mean(axis=1)
            synth_flat = synthetic_data.mean(axis=1)
        elif flatten_method == "last":
            real_flat = real_data[:, -1, :]
            synth_flat = synthetic_data[:, -1, :]
        elif flatten_method == "flatten":
            real_flat = real_data.reshape(real_data.shape[0], -1)
            synth_flat = synthetic_data.reshape(synthetic_data.shape[0], -1)
        else:
            raise ValueError(f"Unknown flatten_method: {flatten_method}")
    else:
        real_flat = real_data
        synth_flat = synthetic_data

    # 抽取部分样本用于可视化
    n_viz = min(n_samples, len(real_flat), len(synth_flat))
    idx_real = np.random.choice(len(real_flat), n_viz, replace=False)
    idx_synth = np.random.choice(len(synth_flat), n_viz, replace=False)

    real_sample = real_flat[idx_real]
    synth_sample = synth_flat[idx_synth]

    # PCA - 用真实数据拟合，再对真实数据和合成数据分别做变换
    n_features = real_sample.shape[1] if real_sample.ndim > 1 else 1
    n_pca = min(2, n_features, n_viz)
    pca = PCA(n_components=n_pca)
    pca.fit(real_sample)
    real_pca = pca.transform(real_sample)
    synth_pca = pca.transform(synth_sample)

    # t-SNE - 将真实数据和合成数据放在一起拟合，以便在同一空间中比较
    combined = np.vstack([real_sample, synth_sample])
    perplexity = min(40, max(2, n_viz // 4))
    n_tsne = min(2, n_features)
    tsne = TSNE(
        n_components=n_tsne, perplexity=perplexity, max_iter=1000, random_state=random_state
    )
    combined_tsne = tsne.fit_transform(combined)
    real_tsne = combined_tsne[:n_viz]
    synth_tsne = combined_tsne[n_viz:]

    # constrained_layout 在计算布局时会为总标题预留空间。
    # tight_layout 无法做到这一点：如果先在绘图区上方放置总标题，再调用它，
    # 就会出现警告“The figure layout has changed to tight”（图形布局已切换为紧凑布局），每个渲染该图的 notebook
    # 都会在输出中显示这条警告。
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

    # 适用于灰度显示的样式常量
    real_color = COLORS["blue"]
    synth_color = COLORS["amber"]
    marker_size = 25
    alpha = 0.6

    # PCA 图（当 n_features < 2 时，处理 1 维情形）
    pca_y_real = real_pca[:, 1] if n_pca >= 2 else np.zeros(len(real_pca))
    pca_y_synth = synth_pca[:, 1] if n_pca >= 2 else np.zeros(len(synth_pca))
    axes[0].scatter(
        real_pca[:, 0],
        pca_y_real,
        c=real_color,
        marker="o",
        s=marker_size,
        alpha=alpha,
        label="Real",
        edgecolors="none",
    )
    axes[0].scatter(
        synth_pca[:, 0],
        pca_y_synth,
        c=synth_color,
        marker="x",
        s=marker_size,
        alpha=alpha,
        label="Synthetic",
        linewidths=1.5,
    )
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2" if n_pca >= 2 else "")
    # 显示文字：PCA 投影
    axes[0].set_title("PCA Projection")
    axes[0].legend(loc="upper right", framealpha=0.9)

    # t-SNE 图（当 n_features < 2 时，处理 1 维情形）
    tsne_y_real = real_tsne[:, 1] if n_tsne >= 2 else np.zeros(len(real_tsne))
    tsne_y_synth = synth_tsne[:, 1] if n_tsne >= 2 else np.zeros(len(synth_tsne))
    axes[1].scatter(
        real_tsne[:, 0],
        tsne_y_real,
        c=real_color,
        marker="o",
        s=marker_size,
        alpha=alpha,
        label="Real",
        edgecolors="none",
    )
    axes[1].scatter(
        synth_tsne[:, 0],
        tsne_y_synth,
        c=synth_color,
        marker="x",
        s=marker_size,
        alpha=alpha,
        label="Synthetic",
        linewidths=1.5,
    )
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2" if n_tsne >= 2 else "")
    # 显示文字：t-SNE 投影
    axes[1].set_title("t-SNE Projection")
    axes[1].legend(loc="upper right", framealpha=0.9)

    fig.suptitle(title, fontsize=14, fontweight="semibold")

    return fig


# =============================================================================
# 模块导出项
# =============================================================================

__all__ = [
    # 调色板
    "COLORS",
    "GRAYSCALE",
    # Matplotlib 样式
    "ML4T_LIGHT_STYLE",
    "ML4T_DARK_STYLE",
    # 应用样式
    "apply_ml4t_style",
    # 调色板辅助函数
    "ml4t_palette",
    "ml4t_diverging",
    # 图表辅助函数
    "annotate_peak",
    "add_regime_shading",
    "format_pct_axis",
    "add_message_title",
    "show_with_alt",
    "label_line_ends",
    "zero_line",
    "upper_triangle_mask",
    "style_subplot_titles",
    "SUBPLOT_TITLE_SIZE",
    # 本书专用
    "ML4T_STYLE",
    "HAS_PLOTLY",
    "save_figure",
    "plot_fidelity_comparison",
]
