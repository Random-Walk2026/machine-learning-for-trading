# 中文说明
# 测试 case_studies/utils/feature_engineering.py 中第 03 阶段共用的绘图辅助函数。
#
# 这些测试验证以下行为：
# - plot_coverage_through_time：第 03 阶段的笔记本传入的数据框中，覆盖率从零开始，
#   此时高覆盖率区段在坐标轴上边框下方仍清晰可见。如果传入的数据框本就稠密，
#   辅助函数仍会按设计放大显示。
# - plot_persistence：左侧子图比右侧宽，右侧子图的 x 轴标签完整地绘制在图内，
#   不会被图的边缘截断。
# - plot_persistence：即使特征名和案例研究中实际使用的一样长，
#   滞后子图也能保持其宽度。
# - _bootstrap_median_interval：区间带由数值本身决定，
#   与数值的传入顺序无关。
# - _cycle：任意两个序列的颜色和线型组合都不同，六个序列各用一种颜色，
#   读者在页面上和灰度显示下都能分辨。
# - plot_persistence：传入的面板数据可以使用任意精度的时间戳，
#   不限于 Python datetime 所用的微秒精度。
# - plot_timing_contract：无论登记表声明哪些特征族，图例都不会遮挡任何条形。
# - plot_redundancy_clusters：截断阈值上方的连线可以与绘制各个簇时
#   可能用到的每一种颜色区分开来。
#
# 八个 03_financial_features 笔记本都会绘制这两种图，因此这里一旦出现回归，
# 就会同时影响八个渲染页面。
"""Tests for the shared stage-03 figure helpers in case_studies/utils/feature_engineering.py.

Pins:
- plot_coverage_through_time: the dense stretch stays visible below the top spine when the
  frame starts at zero, which is what the stage-03 notebooks pass, while the zoom the
  helper exists for still happens on an already-dense frame.
- plot_persistence: the left panel is the wider of the two, and the right panel's x-axis
  label is drawn inside the figure rather than cut off at the edge.
- plot_persistence: the lag panel keeps its width when the feature names are as long as
  the case studies actually make them.
- _bootstrap_median_interval: the ribbon is a function of the values, not of the order
  they arrive in.
- _cycle: no two series share a colour and a style, and six series get six colours a
  reader can tell apart on the page and in gray.
- plot_persistence: the panel it is handed can be stamped at any precision, not only
  the microseconds a Python datetime happens to carry.
- plot_timing_contract: the legend is clear of every bar, whatever the register declares.
- plot_redundancy_clusters: the links above the cut are separable from every colour a
  cluster can be drawn in.

All eight 03_financial_features notebooks draw both, so a regression here is a regression
in eight rendered pages at once.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import matplotlib

matplotlib.use("Agg")

import numpy as np
import polars as pl
import pytest
from matplotlib.figure import Figure

import case_studies.utils.feature_engineering as fe


@pytest.fixture
def captured(monkeypatch) -> list[Figure]:
    # 中文说明
    # 截获辅助函数原本要显示的图，以便测量。
    """Intercept the figure the helper would display, so it can be measured."""
    figures: list[Figure] = []
    monkeypatch.setattr(fe, "show_with_alt", lambda fig, alt: figures.append(fig))
    return figures


def _dates(n: int) -> list[date]:
    return [date(2018, 1, 1) + timedelta(days=i) for i in range(n)]


def _coverage(warmups: dict[str, int], n: int = 400) -> pl.DataFrame:
    frame = {"timestamp": _dates(n)}
    for family, w in warmups.items():
        frame[family] = [0.0] * w + [1.0] * (n - w)
    return pl.DataFrame(frame)


def test_coverage_leaves_the_dense_stretch_visible_below_the_spine(captured) -> None:
    # 第 03 阶段的笔记本传入的是应用空值处理策略前的面板数据，因此每个特征族的覆盖率
    # 都从零开始。上限固定为 1.0005 时，平坦区段会被坐标轴上边框遮住。
    fe.plot_coverage_through_time(
        _coverage({"momentum": 21, "volatility": 63, "flow": 252}),
        title="t",
        alt="a",
    )
    (fig,) = captured
    bottom, top = fig.axes[0].get_ylim()
    headroom = (top - 1.0) / (top - bottom)
    assert headroom > 0.02, f"the stretch at 1.0 sits {headroom:.2%} below the top of the axis"


def test_coverage_still_zooms_when_the_frame_is_already_dense(captured) -> None:
    # 辅助函数调整坐标轴范围就是为了处理这种情况：如果矩阵各处的密度都达到 99%，
    # 就不能让它在完整的 0-1 坐标轴顶端显示成一条水平线。
    n = 400
    frame = pl.DataFrame({"timestamp": _dates(n), "momentum": [0.99] * n, "flow": [0.995] * n})
    fe.plot_coverage_through_time(frame, title="t", alt="a")
    (fig,) = captured
    bottom, top = fig.axes[0].get_ylim()
    assert bottom > 0.98, "an already-dense frame must still be zoomed, not pinned near zero"
    assert top - 1.0 < 0.001, "and must not gain the headroom a full-range frame needs"


def _panel(
    n_entities: int = 8, n_days: int = 120, columns: list[str] | None = None
) -> tuple[pl.DataFrame, list[str], list[date]]:
    rng = np.random.default_rng(0)
    columns = list(columns) if columns else ["mom_21d", "vol_63d"]
    days = _dates(n_days)
    level = {f"E{i}": rng.normal(0, 1, len(columns)) for i in range(n_entities)}
    rows = []
    for day in days:
        for entity, value in level.items():
            level[entity] = 0.97 * value + rng.normal(0, 0.25, len(columns))
            rows.append({"symbol": entity, "timestamp": day, **dict(zip(columns, level[entity]))})
    return pl.DataFrame(rows), columns, [d for d in days if d.day in (1, 15)]


def test_persistence_gives_the_lag_panel_the_greater_width(captured) -> None:
    panel, columns, schedule = _panel()
    fe.plot_persistence(
        panel, columns, entity="symbol", max_lag=10, decision_dates=schedule, title="t", alt="a"
    )
    (fig,) = captured
    left, right = fig.axes[0].get_position().width, fig.axes[1].get_position().width
    assert left > right, "the panel the prose reads off must not be the compressed one"


def test_persistence_draws_its_right_hand_axis_label_inside_the_figure(captured) -> None:
    # 这里的特征名与案例研究中实际使用的一样长。它们用作右侧子图的 y 轴刻度标签，
    # 因此决定了 x 轴标签还能分到多少宽度。这就是为什么 cme_futures 中出现了这个问题，
    # 而只有两个短列名的示例图中没有出现。
    panel, columns, schedule = _panel(
        columns=[
            "realised_vol_63d",
            "momentum_since_21d",
            "turnover_zscore_252d",
            "spread_bps_median_21d",
        ]
    )
    fe.plot_persistence(
        panel, columns, entity="symbol", max_lag=10, decision_dates=schedule, title="t", alt="a"
    )
    (fig,) = captured
    fig.canvas.draw()
    label = fig.axes[1].xaxis.get_label()
    extent = label.get_window_extent(fig.canvas.get_renderer())
    assert extent.x1 <= fig.bbox.x1, "the label runs off the right edge and is cut mid-word"
    assert extent.x0 >= fig.bbox.x0


LONG_NAMES = [
    "funding_half_life_14d",
    "premium_quantile_pos_30d",
    "premium_vol_ratio_7d_30d",
    "funding_rate_zscore_72h",
]


def test_persistence_keeps_the_lag_panel_wide_under_long_feature_names(captured) -> None:
    # `tight_layout` 会将每个绘图区及其附属元素一起排版。列出特征名的图例
    # 在左侧子图下方居中，比子图本身宽得多，因此这一列按图例宽度分配空间，
    # 绘图区被挤进剩余空间。实测滞后子图仅占整幅图宽度的 27%，
    # 而将图例归入整幅图时则占 43%。
    # crypto_perps_funding 中的特征名就是这样的长度，报告的问题是两个子图
    # 都挤在整幅图的左半边。
    panel, columns, schedule = _panel(columns=LONG_NAMES)
    fe.plot_persistence(
        panel, columns, entity="symbol", max_lag=10, decision_dates=schedule, title="t", alt="a"
    )
    (fig,) = captured
    lag_panel = fig.axes[0].get_position().width
    assert lag_panel > 0.40, (
        f"the lag panel holds {lag_panel:.0%} of the figure width; something anchored to "
        "the axes is being packed with them"
    )


@pytest.mark.parametrize("unit", ["us", "ms", "ns"])
def test_persistence_draws_a_panel_stamped_at_any_precision(captured, unit) -> None:
    # 两个滞后映射都使用 `replace_strict`，它根据传入的 Python 对象确定输出类型，
    # 而不沿用被替换列的类型。Python 的 datetime 精度为微秒。
    # 对于时间戳精度为毫秒的面板数据，随后的连接操作会直接抛出异常，
    # 导致整幅图都无法绘制。Binance 使用毫秒时间戳，
    # 因此 crypto_perps_funding 的每个数据框都使用 `datetime[ms]`。该案例的笔记本仅转换了
    # 自己传入的数据框，这只解决了一个调用方的问题，辅助函数本身的问题依然存在。
    panel, columns, schedule = _panel()
    panel = panel.with_columns(
        pl.col("timestamp").cast(pl.Datetime(time_unit=unit, time_zone="UTC"))
    )
    schedule = [
        d.replace(tzinfo=UTC)
        if isinstance(d, datetime)
        else datetime(d.year, d.month, d.day, tzinfo=UTC)
        for d in schedule
    ]
    fe.plot_persistence(
        panel, columns, entity="symbol", max_lag=10, decision_dates=schedule, title="t", alt="a"
    )
    (fig,) = captured
    assert fig.axes[0].get_lines(), "the autocorrelation panel drew nothing"


def test_timing_contract_keeps_its_legend_clear_of_every_bar(captured) -> None:
    # 登记表声明特征族，绘图区为每个特征族增加一行。案例研究声明的特征族越多，
    # 最底行伸入图例下方的部分就越多，因为图例固定在绘图区左下角。
    # us_firm_characteristics 有八个特征族，此时图例项横跨
    # `interaction` 条形，还碰到了下方的刻度标签。
    families = [
        fe.FeatureFamily(
            name=name,
            pattern=f"{name}_*",
            role="signal",
            hypothesis="h",
            inputs="close",
            lookback=20 + 5 * i,
            lag=2 if i % 2 else 0,
            frame="cross-sectional",
            representation="z-score",
            failure_mode="f",
        )
        for i, name in enumerate(
            ["momentum", "volatility", "volume", "value", "quality", "carry", "flow", "interaction"]
        )
    ]
    fe.plot_timing_contract(families, bar_unit="sessions", title="t", alt="a")
    (fig,) = captured
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes = fig.axes[0]
    bars = [patch.get_window_extent(renderer) for patch in axes.patches]
    legend = fig.legends[0].get_window_extent(renderer)
    for bar in bars:
        assert not legend.overlaps(bar), "the legend is drawn on top of a family's bar"
    assert legend.y1 <= axes.get_window_extent(renderer).y0, "the legend is inside the axes"

    # 同一个角落也出现了同样的问题：位置固定为 -0.45 时，这个标签落在最底行高度为 0.55 的条形内，
    # 重叠程度取决于特征族的数量。
    decision = next(t for t in axes.texts if t.get_text() == "decision")
    label = decision.get_window_extent(renderer)
    for bar in bars:
        assert not label.overlaps(bar), "the decision label is drawn on top of a family's bar"


def test_bootstrap_interval_does_not_depend_on_the_order_of_its_values() -> None:
    # 调用方从 `group_by` 的结果中读取这些值，Polars 不保证结果的行序，
    # 而 `rng.choice` 按索引抽样。因此，同一批实体只要顺序不同，即使用同一个随机种子，
    # 得到的区间带也会不同，F6 中的区间带每次重新运行都会移动 (#329)。
    values = np.array([0.9, 0.1, 0.55, 0.42, 0.7, 0.33, 0.61, 0.28, 0.84, 0.05, 0.5, 0.47])
    first = fe._bootstrap_median_interval(values, seed=42)
    assert first == fe._bootstrap_median_interval(values[::-1], seed=42)
    assert first == fe._bootstrap_median_interval(
        np.random.default_rng(7).permutation(values), seed=42
    )


def test_cycle_never_draws_two_series_the_same_way() -> None:
    # 六种色相搭配四种线型，共有 24 种组合。二十种就已远超这批材料中任何一幅
    # 覆盖率图的需要，其中用得最多的也只有十一种。
    assert len(set(fe._cycle(24))) == 24


def test_cycle_tells_six_families_apart_on_hue_alone() -> None:
    # 前六个序列用遍整套调色板，颜色互不重复，因此读者无需查看线型
    # 就能区分它们。以前 COLOR_CYCLER 的最后一种颜色是 `slate`，也是深蓝色，
    # 当时必须借助线型才能区分。现在调色板的最后一种颜色是 `recede`。
    from utils.style import COLORS

    six = fe._cycle(6)
    assert len({color for color, _ in six}) == 6
    assert {style for _, style in six} == {"-"}
    assert COLORS["slate"] not in {color for color, _ in six}


def test_cycle_parts_a_seventh_family_from_the_first() -> None:
    # 用完整套调色板后，色相会重复，因此必须靠线型区分序列。
    seven = fe._cycle(7)
    assert seven[6][0] == seven[0][0]
    assert seven[6][1] != seven[0][1]


def test_redundancy_clusters_draw_above_the_cut_unlike_any_cluster() -> None:

    from matplotlib.colors import to_rgb

    from utils.style import COLORS

    def distance(a: str, b: str) -> float:
        return float(np.linalg.norm(np.array(to_rgb(a)) - np.array(to_rgb(b))))

    # 截断阈值以下的部分都属于有实际含义的簇，阈值以上的部分都是
    # 背景。背景原先使用 `neutral`，色值为 #334155，与 `slate` 的距离为 0.13，
    # 与 `blue` 的距离为 0.29。因此，阈值上方的连线、深蓝色的簇和石板色的簇
    # 混在一起难以分辨，图中本要展示的结构也看不出来。
    # 调色板只用五种色相也是出于同一原因：第六种就是另一种深蓝色。
    cluster_colors = [color for color, _ in fe._cycle(5)]
    assert len(set(cluster_colors)) == 5
    assert COLORS["slate"] not in cluster_colors

    for color in cluster_colors:
        gap = distance(COLORS["recede"], color)
        assert gap > 0.35, f"background {COLORS['recede']} sits {gap:.2f} from cluster {color}"
