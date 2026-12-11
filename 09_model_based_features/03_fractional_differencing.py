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
# <a id="fractional-differencing"></a>
#
# # 分数阶差分
#
# **第 9 章｜第 9.1 节**
#
# **Docker 镜像**：`ml4t`
#
# 对价格序列做一次差分可以获得平稳序列，却也丢失了水平信息。价格在近期区间中接近顶部还是底部，本来有信息价值，仅看收益率已无从得知。**分数阶差分**以非整数阶数进行差分，目标是让序列达到平稳要求，同时保留一部分水平信息。
#
# **学习目标**
#
# - 解释以非整数阶数对序列作差分的含义，并读懂实现差分的权重。
# - 对一系列不同阶数施加变换，比较保留多少原水平与平稳性检验的证据有多强。
# - 说明变换会损失样本开头多少条观测，以及为什么答案取决于所选的边界处理惯例。
# - 在不搜索最终用于检验模型的样本的前提下，选择分数阶次。
#
# **对应书中内容**
#
# 第 9 章第 9.1 节（诊断与平稳性特征）。
#
# **先修知识**
#
# 平稳性的含义与 ADF 检验见 `01_visual_diagnostics`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 分数阶差分：在保留记忆的同时使序列平稳化。
"""Fractional Differencing - achieve stationarity while preserving memory."""

import logging
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.engineer.features.fdiff import (
    fdiff_diagnostics,
    ffdiff,
    find_optimal_d,
    get_ffd_weights,
)
from ml4t.engineer.logging import setup_logging
from plotly.subplots import make_subplots
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller

from data import load_etfs
from utils.style import COLORS, show_plotly_with_alt

# 特征库的逐次计时反映本机运行情况，与数据无关。
setup_logging(level=logging.ERROR)
# 在部分执行路径中，库内的 ADF 辅助函数还同时运行 KPSS。若统计量超过 KPSS 查表范围，每次调用都会发出这个警告。
warnings.filterwarnings(
    "ignore",
    message="The test statistic is outside of the range of p-values",
    category=InterpolationWarning,
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-01-01"
FFD_THRESHOLD = 1e-4

# %% [markdown]
# <a id="what-a-fractional-difference-is"></a>
#
# ## 什么是分数阶差分？
#
# 一阶差分将 $x_t$ 替换为 $x_t - x_{t-1}$。若把它写作对历史值的加权和 $1 \cdot x_t - 1 \cdot x_{t-1}$，对应权重为 $[1, -1, 0, 0, \dots]$。做两次差分则得到 $[1, -2, 1, 0, \dots]$。对非整数 $d$，将 $(1 - L)^d$ 作二项展开，便得到 $d$ 阶**分数阶差分**的权重，其中 $L$ 为将序列向过去移一期的滞后算子：
#
# $$w_0 = 1, \qquad w_k = -w_{k-1}\,\frac{d - k + 1}{k}$$
#
# 取 $d = 1$ 时，展开到第二项即终止，正好是普通的一阶差分。如果 $d$ 介于零和一之间，展开则永不终止。$w_0 = 1$ 之后的每个权重均为负且逐渐趋于零，变换相当于用当天的数值减去对全部历史作衰减加权的平均。在 $d = 1$ 时，这个平均只剩昨天的值，即普通差分；阶数小于一时，权重分布在数百个交易日上，这一段历史记忆正是普通差分舍弃的部分。
#
# 实务中，尾部权重变得可忽略时便截断。`FFD_THRESHOLD` 指定截断门槛：绝对值小于门槛的权重被舍弃，剩下的权重数就是变换所用固定窗口的宽度。阈值因此同时决定对理论变换的近似程度，以及每个输出值需要多长历史，后文将专门研究。

# %% [markdown]
# <a id="the-series"></a>
#
# ## 示例序列
#
# 使用一个 ETF 面板、九年的日收盘价，全程对**对数**价格施加变换。取对数很重要，因为滤波器是线性的。在对数价格上，输出是对数收益率的加权组合，再加对数水平的一小部分；若直接用*价格*，水平项会随价格自身的尺度变化。残余水平项不会消失，下文通过权重之和解释这一点：若把所有价格乘以常数，所有输出都会平移，幅度等于权重之和乘以该常数的对数。因此是降低对价格尺度的依赖，并未实现完全无关。

# %%
all_etfs = load_etfs()


def load_etf(symbol: str) -> pl.DataFrame:
    # 中文说明
    # 从面板中取一个代码，在指定日期范围内按交易日先后排列。
    """One symbol from the panel, inside the requested window, in session order."""
    return (
        all_etfs.filter(pl.col("symbol") == symbol)
        .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
        .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
        .sort("timestamp")
    )


spy = load_etf("SPY")
log_prices = spy["close"].log()
# 显示文字：SPY：`{spy.height:,}` 个交易日（`{spy['timestamp'].min()}` 至 `{spy['timestamp'].max()}`）
print(f"SPY: {spy.height:,} sessions ({spy['timestamp'].min()} to {spy['timestamp'].max()})")

# %% [markdown]
# <a id="the-weights-and-what-the-truncation-leaves-behind"></a>
#
# ## 权重，以及截断后留下了什么
#
# 各阶权重序列均从 $w_0 = 1$ 起步，阶数的差异全体现在尾部。第一项对任何阶数都相同，所以将其略去，在对数纵轴上绘制其余权重的绝对值，即可直接对比衰减速度。
#
# 分两部分读图。滞后一阶的权重恰为 $-d$，所以较高阶数的即时修正更大，起点位于其他曲线上方。随后各对曲线都会相交，因为低阶数衰减较慢，远端权重最后反而较大。交点位置差异很大：相距较远的阶数在头十到二十阶便交叉，相邻的低阶数则会彼此贴近数百阶才交叉。各线终点代表其窗口边界，各结束位置的先后次序不会反转。

# %%
D_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def sequential_shades(start: str, stop: str, n: int) -> list[str]:
    # 中文说明
    # 为有序变量在两种调色板颜色间插值得到 *n* 种颜色。
    """*n* colors interpolated between two palette entries, for an ordered variable."""
    low = np.array([int(start[i : i + 2], 16) for i in (1, 3, 5)])
    high = np.array([int(stop[i : i + 2], 16) for i in (1, 3, 5)])
    return [
        "#{:02x}{:02x}{:02x}".format(*(low + (high - low) * t).astype(int))
        for t in np.linspace(0, 1, n)
    ]


d_shades = sequential_shades(COLORS["blue"], COLORS["copper"], len(D_GRID))

fig = go.Figure()
for d, color in zip(D_GRID, d_shades):
    weights = get_ffd_weights(d, threshold=FFD_THRESHOLD)
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(weights))),
            y=np.abs(weights[1:]),
            mode="lines",
            name=f"d={d}",
            line=dict(color=color, width=2),
        )
    )

# 显示文字：较低阶数衰减较慢，因此需要更长的回看窗口
# 显示文字：滞后交易日数
# 显示文字：权重绝对值，对数刻度
fig.update_layout(
    title="A lower order decays more slowly, so its window reaches further back",
    xaxis_title="Lag in sessions",
    yaxis_title="Weight magnitude, log scale",
    yaxis=dict(type="log", exponentformat="power"),
)
# 显示文字：六条曲线各代表一个分数阶数，在对数纵轴上展示不同滞后阶数对应的权重绝对值。首个滞后的权重绝对值就是阶数本身，因此最高阶曲线起点最高。曲线随后相交，相距较远的阶数在头几十阶内便相交，相邻低阶数则在图的远右端才相交，此后较低阶数的权重更大。各线在权重低于截断阈值处结束，阶数越低，终点越靠右。
show_plotly_with_alt(
    fig,
    "Six lines on a log vertical axis, one per fractional order, each showing the "
    "magnitude of the weights against the lag they apply to. At the first lag the highest "
    "fractional order sits highest, because that weight is the order itself. The lines "
    "then cross, the widely separated orders within the first tens of lags and the "
    "neighbouring low orders only far to the right, after which the lower orders lie "
    "above. Each line ends where its weights fall under the truncation threshold, and the "
    "lower the order the further right that is.",
)

# %% [markdown]
# 下方两列体现截断的代价。窗口宽度是每个输出值所需的历史交易日数。权重之和则说明将常数一输入后会得到什么。理论上，对任何未截断的正分数阶差分，权重和均为零，常数映射为零，水平完全消除。截断后留下一小段正的余量，故变换结果除了差分波动，还带有原水平的相应比例。低阶时余量较大，从另一个角度看，这就是「低阶保留记忆」。

# %%
weight_table = pd.DataFrame(
    [
        {
            "d": d,
            "window_sessions": len(get_ffd_weights(d, threshold=FFD_THRESHOLD)),
            "weight_sum": get_ffd_weights(d, threshold=FFD_THRESHOLD).sum(),
        }
        for d in D_GRID
    ]
)
display(weight_table)

# %% [markdown]
# <a id="the-boundary-convention-and-the-observations-it-costs"></a>
#
# ## 边界处理惯例与损失的观测数
#
# `ffdiff` 采用**边界处允许部分窗口**的做法。样本起始处还没有完整历史，便只用当时可用的权重，也给出一个数值。这样没有空值，行数完整，颇为方便，但靠前的观测其实使用了比后面更短的滤波器。
#
# **完整窗口**惯例（Lopez de Prado，2018）将这些行视为不可用。作为模型特征时应采用这个约定，否则一列特征开头几百个值采用了不同算法，相当于一开始就悄然引入了状态变化。
#
# 实现只需一行：若 `width` 是权重数量，最初 `width - 1` 行没有完整窗口，应置空。这些行的数量就是**样本损失**。它是所选阶数的实际代价，后文都会报告。


# %%
def ffd_full_window(series: pl.Series, d: float, threshold: float = FFD_THRESHOLD) -> dict:
    # 中文说明
    # 按完整窗口约定计算分数阶差分并给出诊断结果。
    """Fractional difference under the full-window convention, with its diagnostics."""
    width = len(get_ffd_weights(d, threshold=threshold))
    values = ffdiff(series, d=d, threshold=threshold).to_numpy().copy()

    valid = np.zeros(len(values), dtype=bool)
    valid[width - 1 :] = True
    valid &= ~np.isnan(values)
    values[~valid] = np.nan

    # Polars 区分 NaN 与 null，而 `drop_nulls` 只删除后一种，因此先将预热期转换为 null，让所有下游筛选口径一致。
    return {
        "transformed": pl.Series(series.name, values).fill_nan(None),
        "valid": pl.Series("valid", valid),
        "sample_loss": int((~valid).sum()),
        "d": d,
        "window_sessions": width,
    }


# %% [markdown]
# <a id="reading-the-trade-across-the-grid"></a>
#
# ## 在各阶数组合中观察取舍
#
# 每行将一个阶数施加于 SPY 对数价格，并报告三项结果：预热期损失多少观测，按检验拒绝单位根的证据多强，以及保留了多少原始水平。最后一项用变换序列与其来源对数价格的相关系数度量。

# %%
grid_rows = []
for d in D_GRID:
    result = ffd_full_window(log_prices, d=d)
    valid = result["valid"].to_numpy()
    transformed = result["transformed"].to_numpy()[valid]

    grid_rows.append(
        {
            "d": d,
            "window_sessions": result["window_sessions"],
            "sample_loss": result["sample_loss"],
            "sample_loss_pct": 100 * result["sample_loss"] / len(log_prices),
            "adf_pval": adfuller(transformed, autolag="AIC")[1],
            "corr_with_level": np.corrcoef(log_prices.to_numpy()[valid], transformed)[0, 1],
        }
    )

grid_df = pd.DataFrame(grid_rows)
grid_df["stationary"] = grid_df["adf_pval"] < 0.05
display(grid_df)

# %%
first_stationary = grid_df.loc[grid_df["stationary"], "d"].min()
at_first = grid_df.loc[grid_df["d"] == first_stationary].iloc[0]
# 显示文字：网格中拒绝单位根的最小阶数为 d = `{first_stationary}`，保留与对数价格的相关系数 `{at_first['corr_with_level']:.2f}`，代价为预热期损失 `{at_first['sample_loss']}` 个交易日
print(
    f"Smallest order on the grid that rejects a unit root: d = {first_stationary}, "
    f"keeping correlation {at_first['corr_with_level']:.2f} with the log price "
    f"at a cost of {at_first['sample_loss']} warmup sessions"
)

# %% [markdown]
# 阅读全表时要同时关注三项随阶数一起变化的指标。
#
# 阶数越高，与原始水平的相关性越低，即差分越多，记忆越少。ADF 的 p 值也随之下降，因为承载记忆的部分正是会游走的部分。反直觉的是，样本损失也跟着下降。*较低*阶数的权重需要更久才跌破阈值，因此需要*更宽*的窗口；保留记忆要付出两方面代价，平稳性证据变弱，预热期损失的观测更多。
#
# 网格特意跨过临界点，较低阶数不能拒绝单位根，较高阶数可以。对照判定首次发生变化那一行的相关系数，就能看出本序列在仍能通过平稳性检验时最多可以保留多少记忆。

# %% [markdown]
# <a id="choosing-the-order-without-searching"></a>
#
# ## 不通过搜索选择阶数
#
# 下一步很容易想到在当前样本里搜索刚好通过的最小阶数。但若仍要在同一批数据上评估模型，变换就成为在测试数据上拟合出来的对象，也就带来了相应的前视问题。
#
# 一种替代方法是**按资产类别预设固定阶数**，根据已知的序列特性预先决定，此后保持不变。它不针对任何单只证券寻优，也不从本次样本估计参数，因此可较安全地用于跨证券、跨时期的面板。持续性较强的序列要用较高阶数做更多差分，已具均值回归性质的序列则少一些。

# %%
ASSET_CLASS_D = {
    "equities": 0.4,
    "fixed_income": 0.5,
    "crypto": 0.5,
    "commodities": 0.4,
    "fx": 0.35,
}

display(
    pd.DataFrame(
        [
            {"asset class": name, "d": d, "why": reason}
            for (name, d), reason in zip(
                ASSET_CLASS_D.items(),
                [
                    "moderate persistence in the level",
                    "rates trend for years at a time",
                    "strong trending, short history",
                    "similar persistence to equities",
                    "levels mean-revert, so less differencing is needed",
                ],
            )
        ]
    )
)

# %% [markdown]
# <a id="across-a-panel"></a>
#
# ## 应用于整个面板
#
# 将固定阶数应用于七只 ETF，可观察免搜索规则的代价。同一类中的每只证券都用相同阶数，因此预热期损失相同；部分证券在这一阶数下仍可能未通过平稳性检验。这是所作的取舍。

# %%
ETF_ASSETS = {
    "SPY": "equities",
    "QQQ": "equities",
    "IWM": "equities",
    "TLT": "fixed_income",
    "GLD": "commodities",
    "EFA": "equities",
    "EEM": "equities",
}

panel_rows = []
for symbol, asset_class in ETF_ASSETS.items():
    data = load_etf(symbol)
    if data.height < 100:
        continue
    d = ASSET_CLASS_D[asset_class]
    result = ffd_full_window(data["close"].log(), d=d)
    transformed = result["transformed"].drop_nulls().to_numpy()
    panel_rows.append(
        {
            "symbol": symbol,
            "asset_class": asset_class,
            "d": d,
            "sample_loss": result["sample_loss"],
            "sample_loss_pct": 100 * result["sample_loss"] / data.height,
            "adf_pval": adfuller(transformed, autolag="AIC")[1],
        }
    )

panel_df = pd.DataFrame(panel_rows)
panel_df["stationary"] = panel_df["adf_pval"] < 0.05
display(panel_df)

# %%
not_stationary = panel_df.loc[~panel_df["stationary"], "symbol"].tolist()
# 显示文字：按所属类别的固定阶数处理后，检验仍不支持平稳的证券：`{(', '.join(not_stationary) if not_stationary else 'none')}`（共 `{len(panel_df)}` 只中的 `{len(not_stationary)}` 只）
print(
    f"Symbols still testing non-stationary at their class order: "
    f"{', '.join(not_stationary) if not_stationary else 'none'} "
    f"({len(not_stationary)} of {len(panel_df)})"
)

# %% [markdown]
# 上表在各证券的整个样本上检验，只能描述面板，不应用于选择参数。对于未通过的证券，可以考虑将阶数上调一个网格点，但触发调整的诊断必须只使用训练观测。若诊断用足全样本，就变成由评估期选择参数；即使上调幅度事先固定，调整这一步仍是被测试数据触发的。

# %% [markdown]
# <a id="the-output-a-model-reads"></a>
#
# ## 模型实际读取的输出
#
# 特征表将变换列与其有效性掩码配对。下游按掩码筛选，每个使用该列的模型都会排除预热期，无须额外传递每个序列应排除的行数。

# %%
D_EQUITIES = ASSET_CLASS_D["equities"]
equity_result = ffd_full_window(log_prices, d=D_EQUITIES)

spy_features = spy.select(["timestamp", "close"]).with_columns(
    log_close=pl.col("close").log(),
    return_1d=pl.col("close").pct_change(),
    ffd=equity_result["transformed"],
    ffd_valid=equity_result["valid"],
)

# 显示文字：总行数：`{spy_features.height}`，有效行：`{equity_result['valid'].sum()}`，排除的预热行：`{equity_result['sample_loss']}`
print(
    f"Rows: {spy_features.height}, valid: {equity_result['valid'].sum()}, "
    f"warmup dropped: {equity_result['sample_loss']}"
)
display(spy_features.filter(pl.col("ffd_valid")).tail(10))

# %% [markdown]
# 对比这些行里的 `ffd` 和 `log_close`，就能直接看到前表权重和的作用。变换后的数值，大致以对数价格的相应比例为基准，上面叠加差分波动。这既是「保留记忆」的具体含义，也是变换序列只能近似平稳的原因：残留的水平成分仍随价格水平漂移。

# %% [markdown]
# <a id="what-the-three-transforms-look-like"></a>
#
# ## 三种变换的轨迹
#
# 对比同一序列的原值、一阶差分与分数阶差分。截取最后 500 个交易日，以免较长时间轴将形状压缩到难以辨认。

# %%
DISPLAY_SESSIONS = 500

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Log price, no differencing",
        "Simple return, differenced once",
        f"Fractional difference at d={D_EQUITIES}",
    ],
    vertical_spacing=0.08,
)

tail = slice(-DISPLAY_SESSIONS, None)
sessions = spy["timestamp"].to_list()[tail]
for row, values in enumerate(
    [
        log_prices.to_numpy()[tail],
        spy["close"].pct_change().to_numpy()[tail],
        equity_result["transformed"].to_numpy()[tail],
    ],
    start=1,
):
    fig.add_trace(
        go.Scatter(x=sessions, y=values, mode="lines", line=dict(color=COLORS["blue"])),
        row=row,
        col=1,
    )

# 显示文字：对数价格
fig.update_yaxes(title_text="Log price", row=1, col=1)
# 显示文字：收益率
fig.update_yaxes(title_text="Return", row=2, col=1)
# 显示文字：固定窗口分数阶差分值
fig.update_yaxes(title_text="FFD value", row=3, col=1)
fig.update_xaxes(title_text="Session", row=3, col=1)
# 显示文字：分数阶差分保留了收益率所丢弃的缓慢变化
fig.update_layout(
    height=600,
    showlegend=False,
    title="The fractional difference keeps the slow movement returns discard",
)
# 显示文字：三幅图上下排列，覆盖最后 500 个交易日。上图的对数价格在较宽范围内升降。中图的日收益率围绕零形成噪声带，未见显著趋势。下图的分数阶差分也像收益率那样振荡，但围绕的水平会随上图的形状缓慢漂移。
show_plotly_with_alt(
    fig,
    "Three stacked panels over the last 500 sessions. The top panel, the log price, "
    "rises and falls across a wide range. The middle panel, the daily return, is a band "
    "of noise around zero with no visible trend. The bottom panel, the fractional "
    "difference, oscillates like the return panel but around a level that drifts with "
    "the shape of the top panel.",
)

# %% [markdown]
# <a id="if-you-must-search-search-forward"></a>
#
# ## 若必须搜索，只用截至训练期的信息
#
# 当固定阶数不适用时，应保证搜索仅读取不用于评估模型的数据。下方函数接收训练截止日期，仅在此前搜索，返回网格中能在训练集拒绝单位根的最小阶数。这是 Lopez de Prado 的惯例：选择诊断可接受的最少差分，因为再增加阶数只会白白丢失记忆。


# %%
SEARCH_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TRAIN_FRACTION = 0.8


def search_d_on_training(series: pl.Series, train_end: int) -> dict:
    # 中文说明
    # 在训练区间内，选择网格中能拒绝单位根的最小阶数。
    """The smallest order on the grid that rejects a unit root inside the training cut."""
    train = series.head(train_end)
    for d in sorted(SEARCH_GRID):
        result = ffd_full_window(train, d=d)
        valid = result["valid"].to_numpy()
        transformed = result["transformed"].to_numpy()[valid]
        if len(transformed) < 50:
            continue
        adf_pval = adfuller(transformed, autolag="AIC")[1]
        if adf_pval < 0.05:
            return {
                "selected_d": d,
                "train_adf_pval": adf_pval,
                "train_corr": np.corrcoef(train.to_numpy()[valid], transformed)[0, 1],
            }
    # 网格中没有一个阶数通过平稳性检验，回退到普通一阶差分。
    return {"selected_d": 1.0, "train_adf_pval": float("nan"), "train_corr": 0.0}


# %%
train_end = int(spy.height * TRAIN_FRACTION)
search = search_d_on_training(log_prices, train_end)

# 显示文字：训练期：`{spy['timestamp'][0]}` 至 `{spy['timestamp'][train_end - 1]}`
print(f"Training: {spy['timestamp'][0]} to {spy['timestamp'][train_end - 1]}")
# 显示文字：测试期：`{spy['timestamp'][train_end]}` 至 `{spy['timestamp'][-1]}`
print(f"Test:     {spy['timestamp'][train_end]} to {spy['timestamp'][-1]}")
# 显示文字：仅在训练数据上选定的 d：`{search['selected_d']}`
print(f"Selected d on training data only: {search['selected_d']}")
# 显示文字：训练期 ADF p 值：`{search['train_adf_pval']:.4f}`
print(f"  training ADF p-value: {search['train_adf_pval']:.4f}")
# 显示文字：训练期与对数价格水平的相关系数：`{search['train_corr']:.4f}`
print(f"  training correlation with the level: {search['train_corr']:.4f}")

test_result = ffd_full_window(log_prices.tail(spy.height - train_end), d=search["selected_d"])
test_values = test_result["transformed"].drop_nulls().to_numpy()
if len(test_values) > 50:
    test_pval = adfuller(test_values, autolag="AIC")[1]
    # 显示文字：所选 d 在测试期的 ADF p 值：`{test_pval:.4f}`
    print(f"Test ADF p-value at the selected d: {test_pval:.4f}")
# 显示文字：供对照，全样本内使序列通过平稳性检验的最小阶数：`{first_stationary}`
print(f"Smallest stationary order over the full sample, for comparison: {first_stationary}")

# %% [markdown]
# 训练集选出的阶数不必等于全样本结果，本样本确实不同。但仅看是否相同无法下判断：两次搜索完全可能在同一网格上自然选中同一点。选择过程能否用于回测，取决于允许它读取哪些观测，而非结果是否碰巧与读了更多数据的搜索一致。

# %% [markdown]
# <a id="the-library-helpers-and-the-convention-they-use"></a>
#
# ## 库内的辅助函数及其边界约定
#
# `find_optimal_d` 在给定范围搜索能通过检验的最小阶数；`fdiff_diagnostics` 报告指定阶数下的 ADF 结果、相关性及权重数。两者都直接使用边界部分窗口的变换，不设有效性掩码，因此其 ADF 检验包含序列开头由不完整滤波器产生的值。
#
# 两种做法实际回答不同的问题，在本例中差异足以改变实际决策。将辅助函数所选阶数隐含的窗口宽度与用于评估它的实际样本长度对照即可看出。

# %%
optimal = find_optimal_d(log_prices, d_range=(0.0, 1.0), step=0.05)
diagnostics = fdiff_diagnostics(log_prices, d=optimal["optimal_d"])

# 显示文字：find_optimal_d 选定 d = `{optimal['optimal_d']:.2f}`
print(f"find_optimal_d selected d = {optimal['optimal_d']:.2f}")
# 显示文字：ADF p 值：`{optimal['adf_pvalue']:.4f}`
print(f"  ADF p-value: {optimal['adf_pvalue']:.4f}")
# 显示文字：与对数价格水平的相关系数：`{optimal['correlation']:.4f}`
print(f"  correlation with the level: {optimal['correlation']:.4f}")
# 显示文字：隐含窗口宽度：`{diagnostics['n_weights']}` 个交易日
print(f"  window it implies: {diagnostics['n_weights']} sessions")
# 显示文字：样本中的交易日数：`{spy.height}`
print(f"  sessions in the sample: {spy.height}")
# 显示文字：权重之和：`{diagnostics['weight_sum']:.4f}`
print(f"  weight sum: {diagnostics['weight_sum']:.4f}")

# %% [markdown]
# 要把最后三行合起来读。辅助函数选出的阶数需要的窗口比用于选择它的样本还长，所以按完整窗口约定，没有一个观测能凑齐所需历史，变换在此数据上无定义。它测试的每个数值都来自一个始终未填满的部分滤波器。辅助函数按自身约定正常工作，采用其结果前，应检查这个约定是否符合用途。

# %% [markdown]
# <a id="three-distributions"></a>
#
# ## 三种分布
#
# 最后比较每种变换对数值分布的影响，这与观察变换后路径形状是两个问题。

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[
        "Log price",
        "Simple return",
        f"Fractional difference, d={D_EQUITIES}",
    ],
)

for column, values in enumerate(
    [
        log_prices.drop_nulls().to_numpy(),
        spy["close"].pct_change().drop_nulls().to_numpy(),
        equity_result["transformed"].drop_nulls().to_numpy(),
    ],
    start=1,
):
    fig.add_trace(
        go.Histogram(x=values, nbinsx=50, marker=dict(color=COLORS["blue"])), row=1, col=column
    )

fig.add_vline(x=0, line=dict(color=COLORS["neutral"], dash="dash", width=1), row=1, col=2)
# 显示文字：对数价格
fig.update_xaxes(title_text="Log price", row=1, col=1)
# 显示文字：收益率
fig.update_xaxes(title_text="Return", row=1, col=2)
# 显示文字：固定窗口分数阶差分值
fig.update_xaxes(title_text="FFD value", row=1, col=3)
fig.update_yaxes(title_text="Count", row=1, col=1)
# 显示文字：差分收窄分布，分数阶差分介于原序列与完整差分之间
fig.update_layout(
    height=350,
    showlegend=False,
    title="Differencing narrows the distribution; the fractional order stops part way",
)
# 显示文字：三个直方图并排，各用自己的横轴刻度。对数价格横跨超过一个完整单位，带有多个峰。简单收益率在零处形成一个狭窄的尖峰，虚线标明零位。分数阶差分的跨度与收益率接近，但中心靠近权重表所指示的水平，偏离零，分布的峰也更宽、更平。
show_plotly_with_alt(
    fig,
    "Three histograms side by side, each on its own horizontal scale. The log price "
    "spreads across more than a full unit with several separate humps. The simple return "
    "is one narrow spike centred on zero, marked by a dashed reference line. The "
    "fractional difference spans about the same width as the return but is centred near "
    "the level shown in the weight table rather than on zero, and its shape is broader "
    "and less peaked.",
)

# %% [markdown]
# 对数价格分布宽且多峰，这是游走的水平序列在直方图中的形态。收益率在零处形成窄峰：该序列是平稳的，不保留价格原先所处水平的信息。分数阶差分的分布宽度与收益率大致相同，因此两者尺度可比。其中心偏离零，是因为差分后仍保留了权重表所示比例的原序列水平。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **阶数决定一项取舍，保留水平信息要付出两种代价。** 阶数越低，保留的水平信息越多，但检验支持平稳性的证据越弱。所需窗口也越宽，因此预热期损失的观测越多。
# 2. **边界约定会改变答案。** 部分窗口法保留每一行，用较短的滤波器计算开头的值；完整窗口法则舍去这些行。一种约定下算出的诊断结果不能直接用于另一种约定。因此，本例中库函数选出的阶数在完整窗口约定下根本无法使用。
# 3. **报告特征时一并报告样本损失。** 样本损失是每条序列开头模型不得读取的行数，取决于阶数和截断阈值。
# 4. **应固定阶数，只有在无法避免时才搜索。** 按资产类别预先指定的阶数并非任何特定情形下的最优值，也并非从数据中估计得出。若必须搜索，应将搜索限于训练区间，并选取通过检验的最小阶数。
# 5. **变换结果并非完全平稳。** 截断后权重之和仍是一个较小的正数，因此输出保留了相应比例的原序列水平，并随之漂移。即使通过检验，水平成分依然存在。
#
# **已知限制。** 这里用 ADF 检验判断平稳性。它只是一种检验，对缓慢均值回归的备择假设检验功效较低，因此通过检验并不能证明该差分阶数已经足够。各资产类别的阶数取自惯例，并非测量结果。面板分析仅在一个九年窗口中对每类资产使用同一阶数；若使用更长且包含不同波动率状态的样本，通过检验的证券可能会改变。
#
# **下一步**：`04_kalman_filter` 介绍如何从含噪序列中提取潜在水平，`05_spectral_features` 介绍如何用频率描述序列。
