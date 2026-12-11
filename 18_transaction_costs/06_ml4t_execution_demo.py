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
# <a id="ml4t-library-market-impact-models"></a>
#
# # ML4T 库：市场冲击模型
#
# **Docker 镜像**：`ml4t`
#
# 前面的笔记本手工推导了冲击模型。回测需要在每笔成交时调用这些模型，`ml4t.backtest.execution` 提供了四种实现：
#
# 1. **NoImpact** 不计冲击成本。回测默认如此，这也解释了为什么交易频繁的策略在回测中显得格外出色。
# 2. **LinearImpact** 按成交量参与率成比例计费。
# 3. **SquareRootImpact** 按波动率与参与率平方根的乘积成比例计费，曲线形状与 `03_market_impact_calibration` 的论证一致。
# 4. **PowerLawImpact** 将指数作为参数，因此既能表示上述两种形状，也能表示介于两者之间的形状。
#
# 四个模型回答的是同一个问题：在给定市场成交量下，提交这么大的订单，会使价格朝不利于我的方向移动多少？它们都返回**带符号的每股价格变动**：买入取正，卖出取负，因此加到决策价上总会使成交价变差。它们的区别在于函数形状，以及决定冲击幅度的参数。
#
# **学习目标**
#
# - 通过同一个接口调用四种模型，并正确理解返回值的符号。
# - 区分冲击模型的指数和系数各自决定什么，并理解为何比较两个模型的冲击水平之前必须统一系数口径。
# - 将冲击模型与参与率上限结合，得到回测实际应记录的成交结果。
# - 在系数未经测量的模型中代入实测的波动率，说明这一做法能证实什么、还有什么无法证实。
# - 理解这些模型没有状态，需要跨子单保留冲击时，自行传递其持续影响。
#
# **书中位置：**第 18 章第 18.4 节。
#
# **预备知识：**冲击系数的经济含义见 [`03_market_impact_calibration`](03_market_impact_calibration.ipynb)，每根行情柱的数量约束见 [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb)。

# %% [markdown]
# <a id="imports--setup"></a>
#
# ## 导入与设置

# %%
# 中文说明
# ML4T 库：市场冲击模型——比较回测可调用的冲击模型接口。
"""ML4T Library: Market Impact Models - Comparing impact model APIs for backtesting."""

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest.execution.impact import (
    LinearImpact,
    MarketImpactModel,
    NoImpact,
    PowerLawImpact,
    SquareRootImpact,
)
from ml4t.backtest.execution.limits import VolumeParticipationLimit
from ml4t.backtest.execution.result import ExecutionResult

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
UNIVERSE = ["SPY", "QQQ", "IWM", "EEM", "DBC"]
LOOKBACK_DAYS = 365
IMPACT_COEFFICIENT = 0.5
SCENARIO_VOLATILITY = 0.02
MAX_PARTICIPATION = 0.10
PARAMETERIZATION_PARTICIPATION = 0.05
PERSISTENCE_FRACTION = 0.50

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用如下。
#
# - `UNIVERSE` 和 `LOOKBACK_DAYS` 确定五只 ETF，以及用来测量价格、成交量和波动率的历史窗口。五只基金的波动率差异足够大，可以清楚地观察模型中波动率项的影响。
# - `IMPACT_COEFFICIENT` 取库中平方根模型的默认系数。这是预设数值，笔记本中每个冲击水平都与它成正比。
# - `SCENARIO_VOLATILITY` 是情景日波动率。需要用一个便于演算的数值代替实测值时都采用它，使各情景可以相互比较。
# - `MAX_PARTICIPATION` 限制每笔订单最多能占用一根行情柱成交量的多少。超过上限时只成交一部分，余量递延。这是在回测中落实限制的必要步骤，否则就等于假定任意规模的订单都可以按同一个价格全部成交。
# - `PARAMETERIZATION_PARTICIPATION` 固定比较五只 ETF 时采用的参与率，这样它们之间唯一变化的输入就是实测波动率。
# - `PERSISTENCE_FRACTION` 表示每笔子单的冲击有多大比例会计入下一笔子单的参考价。库中的模型没有状态，这个比例由笔记本设定，并由笔记本负责传递。

# %% [markdown]
# <a id="part-1-understanding-the-impact-model-api"></a>
#
# ## 第 1 部分：理解冲击模型接口
#
# 所有冲击模型都继承自 `MarketImpactModel`，并实现同一个方法：
#
# ```python
# def calculate(
#     self,
#     quantity: float,    # Order quantity (shares)
#     price: float,       # Current market price
#     volume: float,      # Bar volume (daily, minute, etc.)
#     is_buy: bool,       # Trade direction
# ) -> float:            # Signed per-share price move
# ```
#
# <!-- ml4t-zh-fence:4d257b6468995f34 -->
# **代码注释（中文对照）**
#
# - 第 3 行：订单数量（股）
# - 第 4 行：当前市场价格
# - 第 5 行：行情柱的成交量（日线、分钟线等）
# - 第 6 行：交易方向
# - 第 7 行：带符号的每股价格变动
# <!-- /ml4t-zh-fence -->
#
# 返回值是用货币单位表示的**带符号的每股价格变动**，单位不是基点。买入时为正，卖出时为负，所以加到决策价上总是使成交价朝交易者不利的方向移动。其绝对值就是每股成本。
#
# `volume` 参数需要格外留意，因为回测最容易在这里引入前视信息。一根行情柱的总成交量要等到收盘后才知道，用它确定柱内订单的规模，就用到了下单时未知的信息。可以用截至下单时累计的成交量、滞后值或预测值，也可以等到下一根行情柱执行。以下各例均把成交量当作明确给出的情景输入，不会一边假设在某根行情柱内交易，一边读取该柱最终的成交量。
#
# 这些模型也都**没有状态**：每次调用只处理一笔订单，对之前的订单一无所知。母单分批执行时，这一点很重要，因为永久性冲击是价格变动中不会回撤的部分，之后的每笔子单都要为此付出代价。第 4 部分会在模型外显式传递这种持续影响。

# %%
# 使用默认参数实例化全部四种模型
models = {
    "NoImpact": NoImpact(),
    "LinearImpact": LinearImpact(coefficient=0.1),
    "SquareRootImpact": SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY
    ),
    "PowerLawImpact": PowerLawImpact(coefficient=0.1, exponent=0.5),
}

# 示例交易参数
price = 100.0
volume = 1_000_000  # 日成交量
is_buy = True

# 买入一只股价为 100 美元、日均成交量为 100 万股的股票：参与率分别为 1% / 5% / 10% 时的冲击（价格单位）
impact_comparison = pl.DataFrame(
    [
        {
            "model": name,
            "impact_per_share_1pct_usd": model.calculate(volume * 0.01, price, volume, is_buy),
            "impact_per_share_5pct_usd": model.calculate(volume * 0.05, price, volume, is_buy),
            "impact_per_share_10pct_usd": model.calculate(volume * 0.10, price, volume, is_buy),
        }
        for name, model in models.items()
    ]
)
impact_comparison

# %% [markdown]
# **观察结果**：统一系数、波动率输入和成交量口径后，才能比较模型的冲击水平。这张表用于核对接口和单位，展示不同示例参数得到的差异，不能用来判断哪个模型最准。

# %% [markdown]
# <a id="part-2-model-deep-dive"></a>
#
# ## 第 2 部分：逐一剖析模型
#
# ### LinearImpact
#
# $$\text{Impact} = \text{coefficient} \times \frac{Q}{V} \times P$$
#
# - 简单直观的模型
#
# 整个模型由系数决定。当一笔订单等于市场全部成交量时，系数表示它每股需要让出的价格占股价的比例。对较小的订单，这一比例按参与率等比例缩小。将系数乘以一万，即可得到参与率为 100% 时以基点表示的成本。

# %%
# LinearImpact 敏感性分析
linear = LinearImpact(coefficient=0.1)

participation_rates = np.linspace(0.001, 0.20, 100)
quantities = participation_rates * volume

linear_impacts = [linear.calculate(q, price, volume, is_buy) for q in quantities]
# 显示文字：LinearImpact 的系数为 `{linear.coefficient}`，买入股价为 `{price:.0f}` 美元的股票：
print(f"LinearImpact with coefficient {linear.coefficient}, buying a ${price:.0f} stock:")
for participation in (0.01, 0.10, 1.00):
    impact = linear.calculate(volume * participation, price, volume, is_buy)
    # 显示文字：占成交量的 `{participation:>5.0%}` → 每股 `{impact:.4f}` 美元，合 `{impact / price * 10000:>6.0f}` 个基点
    print(
        f"  {participation:>5.0%} of volume -> ${impact:.4f} per share, "
        f"{impact / price * 10_000:>6.0f} bps"
    )

# %% [markdown]
# **解读输出**：三行结果严格成正比，这正是模型的设定。由此很容易做合理性检查：参与率达到 100% 时，以基点计的成本等于系数乘以一万。这也是模型的弱点，因为正比例关系意味着大额订单中最后一股的成本与第一股相同，而 `03_market_impact_calibration` 拟合平方根曲线所依据的数据与这种假设不符。

# %% [markdown]
# <a id="squarerootimpact-almgren-chriss"></a>
#
# ### SquareRootImpact（Almgren–Chriss）
#
# $$\text{Impact} = \text{coefficient} \times \sigma \times \sqrt{\frac{Q}{ADV}} \times P$$
#
# - 多种资产类别的研究中常用的基准模型
#
# 有两个因素决定冲击的大小。`coefficient` 的作用与线性模型中的系数相同。`volatility` 是该品种日收益率的标准差，决定相同参与率在波动剧烈或平稳的市场中各需负担多少成本。当行情柱短于一天时，`adv_factor` 会将传入的 `volume` 换算成日均成交量。它等于每个交易时段包含的行情柱数，因此日线的取值为一。

# %%
# 不同波动率环境下的 SquareRootImpact
sqrt_low_vol = SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY / 2)
sqrt_mid_vol = SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY)
sqrt_high_vol = SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY * 2)

sqrt_impacts_low = [sqrt_low_vol.calculate(q, price, volume, is_buy) for q in quantities]
sqrt_impacts_mid = [sqrt_mid_vol.calculate(q, price, volume, is_buy) for q in quantities]
sqrt_impacts_high = [sqrt_high_vol.calculate(q, price, volume, is_buy) for q in quantities]
sqrt_10pct_low = sqrt_low_vol.calculate(volume * 0.10, price, volume, is_buy)
sqrt_10pct_mid = sqrt_mid_vol.calculate(volume * 0.10, price, volume, is_buy)
sqrt_10pct_high = sqrt_high_vol.calculate(volume * 0.10, price, volume, is_buy)

# 显示文字：SquareRootImpact 的系数为 `{IMPACT_COEFFICIENT}`，各情景的参与率相同：
print(f"SquareRootImpact with coefficient {IMPACT_COEFFICIENT}, at the same participation:")
for model, impact in (
    (sqrt_low_vol, sqrt_10pct_low),
    (sqrt_mid_vol, sqrt_10pct_mid),
    (sqrt_high_vol, sqrt_10pct_high),
):
    # 显示文字：日波动率 `{model.volatility:.1%}`：每股 `{impact:.4f}` 美元，合 `{impact / price * 10000:.1f}` 个基点
    print(
        f"  volatility {model.volatility:.1%} a day: ${impact:.4f} per share, "
        f"{impact / price * 10_000:.1f} bps"
    )

# %% [markdown]
# **解读输出**：无论参与率多少，波动率翻倍，成本就翻倍，因为波动率直接作为乘数进入模型。这使平方根模型可以对市场状况作出线性模型无法体现的反应。即使订单本身和品种流动性未变，同一品种的同一笔订单在价格波动较大的一周也更昂贵。

# %% [markdown]
# ### PowerLawImpact
#
# $$\text{Impact} = \text{coefficient} \times \left(\frac{Q}{V}\right)^{\text{exponent}} \times P$$
#
# 前两个模型将指数固定，而这个模型允许自行指定。取一即为线性形式，取二分之一即为平方根形式。指数介于零和一之间时曲线为凹，每增加一个单位参与率，成本的增量都会比上一次小。指数超过一时曲线为凸，每增加一个单位参与率，成本的增量都会变大。
#
# - `min_impact` 是每股价格变动绝对值的下限，并非每笔交易收取的固定金额。

# %%
# 不同指数下的 PowerLawImpact
power_linear = PowerLawImpact(coefficient=0.1, exponent=1.0)  # 与 LinearImpact 相同
power_sqrt = PowerLawImpact(coefficient=0.1, exponent=0.5)
power_concave = PowerLawImpact(coefficient=0.1, exponent=0.3)
power_mild_concave = PowerLawImpact(coefficient=0.1, exponent=0.8)

power_impacts_linear = [power_linear.calculate(q, price, volume, is_buy) for q in quantities]
power_impacts_sqrt = [power_sqrt.calculate(q, price, volume, is_buy) for q in quantities]
power_impacts_concave = [power_concave.calculate(q, price, volume, is_buy) for q in quantities]
power_impacts_mild_concave = [
    power_mild_concave.calculate(q, price, volume, is_buy) for q in quantities
]
power_10pct_linear = power_linear.calculate(volume * 0.10, price, volume, is_buy)
power_10pct_sqrt = power_sqrt.calculate(volume * 0.10, price, volume, is_buy)
power_10pct_concave = power_concave.calculate(volume * 0.10, price, volume, is_buy)

# 显示文字：PowerLawImpact 的系数为 `{power_linear.coefficient}`，各情景的参与率相同：
print(f"PowerLawImpact with coefficient {power_linear.coefficient}, at the same participation:")
for model, impact, shape in (
    (power_linear, power_10pct_linear, "linear"),
    (power_sqrt, power_10pct_sqrt, "square root"),
    (power_concave, power_10pct_concave, "strongly concave"),
):
    # 显示文字：指数 `{model.exponent}`：每股 `{impact:.4f}` 美元，合 `{impact / price * 10000:.1f}` 个基点（`{shape}`）
    print(
        f"  exponent {model.exponent}: ${impact:.4f} per share, "
        f"{impact / price * 10_000:.1f} bps ({shape})"
    )

# %% [markdown]
# **观察结果**：指数介于零和一之间时曲线均为凹，指数越小弯曲越明显。当参与率小于一、系数不变时，较小的指数还会抬高冲击水平，所以应当联合选择或估计曲率和系数。

# %% [markdown]
# <a id="part-3-visual-comparison"></a>
#
# ## 第 3 部分：图形比较
#
# 第一张图比较以上各节使用的示例参数。曲线的高低不能用来给模型排名：`SquareRootImpact` 的尺度包含波动率，而 `PowerLawImpact` 不包含。

# %%
fig = go.Figure()
comparison_specs = (
    ("Linear (c=0.1)", linear_impacts, COLORS["blue"], "solid"),
    ("Square root (c=0.5, σ=2%)", sqrt_impacts_mid, COLORS["amber"], "dash"),
    ("Power law (c=0.1, exp=0.5)", power_impacts_sqrt, COLORS["copper"], "dot"),
)
for label, impacts, color, dash in comparison_specs:
    fig.add_scatter(
        x=participation_rates * 100,
        y=[impact / price * 10000 for impact in impacts],
        mode="lines",
        name=label,
        line=dict(width=2.5, color=color, dash=dash),
    )
# 显示文字：不同冲击模型下，买入的带符号冲击随参与率的变化
# 显示文字：参与率（占成交量的百分比）
# 显示文字：买入的带符号冲击（基点）
fig.update_layout(
    title="Signed buy impact against participation rate, by impact model",
    xaxis_title="Participation rate (% of volume)",
    yaxis_title="Signed buy impact (bps)",
    height=500,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=105),
)
# 显示文字：图中展示冲击随参与率变化的三条曲线。线性模型是一条过原点的直线。平方根与幂律模型呈相同的凹形，在参与率接近零时上升迅速，随后逐渐变平。虽然幂律曲线与平方根曲线形状相同，但在几乎整个参与率区间内，幂律曲线都位于三者的最上方。参与率极小时平方根曲线在线性曲线上方，随后很快与之交叉，从此始终位于三条曲线的最下方。
show_plotly_with_alt(
    fig,
    "Three impact curves against participation rate. The linear one is a straight line through "
    "the origin; the square-root and power-law ones share the same concave shape, rising fast "
    "near zero participation and flattening after it. The power-law curve is the highest of the "
    "three over almost the whole range, even though it is the square-root curve that shares its "
    "shape. The square-root curve starts above the linear one at the smallest participations and "
    "crosses below it early, staying the lowest of the three from there on.",
)

# %% [markdown]
# **读图**：仅看函数形式无法判断哪种模型给出的成本最高。虽然幂律模型与平方根模型形状完全一样，图中的幂律曲线却在平方根曲线上方。原因是两者中只有一个乘了波动率，因此系数口径不同。如果把曲线较高理解为模型更悲观，那实际上解读的是系数，而非模型本身。

# %% [markdown]
# <a id="volatility-sets-scale"></a>
#
# ### 波动率决定尺度
#
# 将系数固定为库的默认值，单独改变波动率。因此三条曲线的高度之比恰好等于相应波动率之比。这里单独绘图，是因为本图的纵轴尺度无法与下一张幂律模型的图直接比较。

# %%
volatility_fig = go.Figure()
VOLATILITY_COLORS = ml4t_palette(3, categorical=True)
vol_specs = (
    ("σ=1%", sqrt_impacts_low, VOLATILITY_COLORS[0], "solid"),
    ("σ=2%", sqrt_impacts_mid, VOLATILITY_COLORS[1], "dash"),
    ("σ=4%", sqrt_impacts_high, VOLATILITY_COLORS[2], "dot"),
)
for label, impacts, color, dash in vol_specs:
    volatility_fig.add_scatter(
        x=participation_rates * 100,
        y=[impact / price * 10000 for impact in impacts],
        mode="lines",
        name=label,
        line=dict(width=2.5, color=color, dash=dash),
    )
# 显示文字：不同波动率下，平方根冲击随参与率的变化
# 显示文字：参与率（占成交量的百分比）
# 显示文字：买入的带符号冲击（基点）
volatility_fig.update_layout(
    title="Square-root impact against participation rate, by volatility",
    xaxis_title="Participation rate (% of volume)",
    yaxis_title="Signed buy impact (bps)",
    height=460,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=100),
)
volatility_fig.update_yaxes(rangemode="tozero")
# 显示文字：三条平方根冲击曲线分别对应一种波动率，形状相同，高度与各自用作乘数的波动率成正比。
show_plotly_with_alt(
    volatility_fig,
    "Three square-root impact curves, one per volatility, identical in shape and stacked in "
    "proportion to the volatility that scales them.",
)

# %% [markdown]
# <a id="the-exponent-sets-curvature"></a>
#
# ### 指数决定曲率
#
# 现在固定系数，只改变指数。图中各条曲线的指数都介于零和一之间，因此曲线都是凹的。指数越接近一，凹得越不明显，曲线接近直线时，很容易误读为凸形。

# %%
EXPONENT_COLORS = ml4t_palette(4, categorical=True)
exponent_specs = (
    ("exp=1.0 (linear)", power_impacts_linear, EXPONENT_COLORS[0], "solid"),
    ("exp=0.8", power_impacts_mild_concave, EXPONENT_COLORS[1], "dash"),
    ("exp=0.5", power_impacts_sqrt, EXPONENT_COLORS[2], "dot"),
    ("exp=0.3", power_impacts_concave, EXPONENT_COLORS[3], "dashdot"),
)
exponent_fig = go.Figure()
for label, impacts, color, dash in exponent_specs:
    exponent_fig.add_scatter(
        x=participation_rates * 100,
        y=[impact / price * 10000 for impact in impacts],
        mode="lines",
        name=label,
        line=dict(width=2.5, color=color, dash=dash),
    )

# %%
# 显示文字：不同指数下，幂律冲击随参与率的变化
# 显示文字：参与率（占成交量的百分比）
# 显示文字：买入的带符号冲击（基点）
exponent_fig.update_layout(
    title="Power-law impact against participation rate, by exponent",
    xaxis_title="Participation rate (% of volume)",
    yaxis_title="Signed buy impact (bps)",
    height=480,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=105),
)
exponent_fig.update_yaxes(rangemode="tozero")
# 显示文字：四条幂律冲击曲线共用同一系数。指数为一时是直线。指数越小，曲线向直线上方弯曲得越远，在参与率接近零时上升得越陡。
show_plotly_with_alt(
    exponent_fig,
    "Four power-law impact curves sharing a coefficient. The exponent-one curve is a straight "
    "line; smaller exponents bow further above it and rise more steeply near zero participation.",
)

# %% [markdown]
# **观察结果**：无论参与率多少，波动率翻倍都会使平方根冲击翻倍。改变小于一的正指数会改变曲线的凹度，但要判断哪种形状对应的成本更高，仍须比较系数。

# %% [markdown]
# <a id="part-4-trade-sequence-simulation"></a>
#
# ## 第 4 部分：模拟一连串交易
#
# 将母单拆分为大小相等的子单，日成交量固定。模型没有记忆，因此由笔记本自行将每笔子单冲击的指定比例计入下一笔子单的参考价，见上文的 `PERSISTENCE_FRACTION`。这是笔记本的假设，库本身不跟踪这个比例。对所有模型都采用同一处理方式，以免各模型的比较受不同持续性设定干扰。

# %%
# 模拟一连串交易
total_shares = 100_000
price = 100.0
adv_shares = 1_000_000
n_child_orders = 10
shares_per_order = total_shares / n_child_orders

# 待比较的模型
simulation_models = {
    "NoImpact": NoImpact(),
    "LinearImpact": LinearImpact(coefficient=0.1),
    "SquareRootImpact": SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY
    ),
    "PowerLawImpact": PowerLawImpact(coefficient=0.1, exponent=0.6),
}

# %% [markdown]
# <a id="simulate-multi-order-execution"></a>
#
# ### 模拟多笔订单的执行

# %%
# 模拟订单执行
results = []
for model_name, model in simulation_models.items():
    exec_price = price
    total_cost = 0.0
    fill_prices = []

    for i in range(n_child_orders):
        # 每笔 10,000 股的子单都按完整的 1,000,000 股日均成交量计算参与率。
        impact = model.calculate(shares_per_order, exec_price, adv_shares, is_buy=True)

        # 按计入冲击后的价格成交
        fill_price = exec_price + impact
        fill_prices.append(fill_price)

        # 本次成交的成本
        order_cost = (fill_price - price) * shares_per_order
        total_cost += order_cost

        # 将情景指定比例的冲击传递给下一笔子单。
        exec_price = exec_price + impact * PERSISTENCE_FRACTION

        results.append(
            {
                "model": model_name,
                "order": i + 1,
                "fill_price": fill_price,
                "impact_per_share_usd": impact,
                "cumulative_cost": total_cost,
            }
        )

results_df = pl.DataFrame(results)

# %% [markdown]
# <a id="first-child-unit-oracle"></a>
#
# ### 用首笔子单手算校验单位
#
# 线性模型足够简单，可以手工核算，因此适合在使用后续结果前先确认单位。首笔子单的参与率等于其股数除以日成交量，线性模型返回的带符号变动应等于系数乘以参与率再乘以价格。下方单元分别计算两边的数值，发现两者不一致就抛出异常。

# %% tags=["results"]
first_linear = results_df.filter((pl.col("model") == "LinearImpact") & (pl.col("order") == 1)).row(
    0, named=True
)
first_child_participation = shares_per_order / adv_shares
first_child_impact_per_share = first_linear["impact_per_share_usd"]
expected_impact = LinearImpact().coefficient * first_child_participation * price
if not np.isclose(first_child_impact_per_share, expected_impact):
    raise ValueError("Library linear impact disagrees with coefficient x participation x price")
# 显示文字：**单位校验：**首笔子单为 **`{shares_per_order:,.0f}` 股**，日成交量为 **`{adv_shares:,.0f}` 股**，参与率为 **`{first_child_participation:.1%}`**。库返回的价格变动为**每股 `{first_child_impact_per_share:.4f}` 美元**，相当于 **`{price:.0f}` 美元**参考价的 **`{first_child_impact_per_share / price * 10000:.1f}` 个基点**，与手算结果完全一致。
display(
    Markdown(
        f"**Unit check:** the first child is **{shares_per_order:,.0f} shares** against "
        f"**{adv_shares:,.0f}** of daily volume, a participation rate of "
        f"**{first_child_participation:.1%}**. The library returns "
        f"**${first_child_impact_per_share:.4f} per share**, which is "
        f"**{first_child_impact_per_share / price * 10_000:.1f} bps** of the "
        f"**${price:.0f}** reference price and matches the hand calculation exactly."
    )
)

# %% [markdown]
# <a id="sequence-level-cost-summary"></a>
#
# ### 全部子单的合计成本

# %%
# 执行序列成本汇总：100,000 股，股价 100 美元
sequence_summary_rows = []
for model_name in simulation_models.keys():
    model_data = results_df.filter(pl.col("model") == model_name)
    final_cost = model_data["cumulative_cost"][-1]
    sequence_summary_rows.append(
        {
            "model": model_name,
            "vwap_usd": price + final_cost / total_shares,
            "total_cost_usd": final_cost,
            "cost_bps": final_cost / (price * total_shares) * 10000,
        }
    )
sequence_summary = pl.DataFrame(sequence_summary_rows)
sequence_summary

# %% [markdown]
# **观察结果**：这份汇总固定了母单、子单执行安排以及假设的冲击持续比例。因此，差异来自各模型的示例参数，而非库在累积市场状态。

# %%
# 绘制执行价格路径
fig = go.Figure()
sequence_colors = dict(
    zip(
        ["NoImpact", "LinearImpact", "SquareRootImpact", "PowerLawImpact"],
        ml4t_palette(4, categorical=True),
        strict=True,
    )
)
sequence_dashes = {
    "NoImpact": "solid",
    "LinearImpact": "solid",
    "SquareRootImpact": "dash",
    "PowerLawImpact": "solid",
}
sequence_markers = {
    "NoImpact": (7, "circle"),
    "LinearImpact": (9, "circle"),
    "SquareRootImpact": (6, "diamond"),
    "PowerLawImpact": (7, "circle"),
}
for model_name in simulation_models:
    model_data = results_df.filter(pl.col("model") == model_name)
    marker_size, marker_symbol = sequence_markers[model_name]
    label = "SqRt = Linear (tie)" if model_name == "SquareRootImpact" else model_name
    fig.add_scatter(
        x=model_data["order"].to_list(),
        y=model_data["fill_price"].to_list(),
        mode="lines+markers",
        name=label,
        line=dict(width=2.5, color=sequence_colors[model_name], dash=sequence_dashes[model_name]),
        marker=dict(size=marker_size, symbol=marker_symbol),
    )

fig.add_hline(
    y=price,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="Decision price",
)

# 显示文字：四种冲击模型下各笔子单的成交价
# 显示文字：子单
# 显示文字：成交价（美元）
fig.update_layout(
    title="Fill price by child order, four impact models",
    xaxis_title="Child order",
    yaxis_title="Fill price (USD)",
    height=520,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=105),
)
# 显示文字：图中按子单编号绘制四种模型的成交价，水平虚线标出决策价。无冲击模型的每笔子单都在这条线上成交。其余三条路径从首笔子单起就高于虚线，随后的成交价稳步升高。幂律模型的路径远高于另两条，线性模型与平方根模型的路径则在整个执行序列中完全重合。
show_plotly_with_alt(
    fig,
    "Fill price against child-order number for four models, over a dashed horizontal line at "
    "the decision price. The no-impact path sits on that line for every child. The other three "
    "already start above it on the first child and climb steadily from there, the power-law path "
    "far above the other two, whose linear and square-root paths lie exactly on top of each "
    "other for the whole sequence.",
)

# %% [markdown]
# **读图**：后续子单的成交价上涨，是因为每笔子单的一半冲击被计入下一笔的参考价。如果不作传递，各笔子单就会以同一价格成交，因为模型没有关于此前订单的记忆。
#
# 线性与平方根两条路径完全重合，这一点值得仔细推敲。这里每笔子单占成交量的比例相同，而在这个特定比例上，两组参数算出的冲击恰好相等：线性系数乘以参与率，等于平方根系数乘以波动率再乘以同一参与率的平方根。两者只在这一个参与率上吻合。`05_almgren_chriss_optimal_execution` 特意使用这种匹配方法，剔除冲击水平差异的干扰，单独比较两种形状。只要执行计划让参与率有所变化，两条路径就会立即分开。

# %% [markdown]
# <a id="part-5-a-real-universe-to-price-orders-against"></a>
#
# ## 第 5 部分：用真实的投资标的估算订单成本
#
# 以上均为便于演算的情景数值。从这里开始，使用五只真实 ETF 的成交价格、成交量和收益率的实测波动来估算订单成本，使所考察的参与率和成本接近读者可能真正遇到的情况。
#
# 五只 ETF 按名称固定选取，窗口为数据集最后一年。这是回溯选取的教学样本，投资范围未经事前确定。笔记本没有将任何数据单独留作样本外检验。

# %%
etf_data = load_etfs()

max_date = etf_data["timestamp"].max()
if max_date is None:
    raise ValueError("ETF dataset is empty; cannot parameterize impact models.")
min_date = max_date - timedelta(days=LOOKBACK_DAYS)
etf_filtered = etf_data.filter(
    (pl.col("symbol").is_in(UNIVERSE)) & (pl.col("timestamp") >= min_date)
)
missing_symbols = sorted(set(UNIVERSE) - set(etf_filtered["symbol"].unique().to_list()))
if missing_symbols:
    raise ValueError(f"Missing required ETF symbols: {missing_symbols}")

# %% [markdown]
# <a id="compute-descriptive-inputs-in-polars"></a>
#
# ### 在 Polars 中计算描述性输入
#
# 后面的分析由每只基金的三个数值驱动：平均成交价、参与率所依据的日均成交量，以及日收益率的标准差。最后一项是平方根模型用来调整冲击大小的波动率。同时列出最高价与最低价之差，从另一个角度观察各基金价格的波动幅度。这一价差不代表买卖价差，也没有输入任何模型。

# %%
etf_stats = (
    etf_filtered.sort(["symbol", "timestamp"])
    .with_columns(daily_return=pl.col("close").pct_change().over("symbol"))
    .group_by("symbol")
    .agg(
        observations=pl.len(),
        avg_price=pl.col("close").mean(),
        avg_volume=pl.col("volume").mean(),
        daily_volatility=pl.col("daily_return").std(),
        avg_high_low_range_bps=((pl.col("high") / pl.col("low") - 1) * 10_000).mean(),
    )
    .with_columns(annualized_volatility=pl.col("daily_volatility") * np.sqrt(252))
    .sort("symbol")
)
etf_stats

# %% tags=["results"]
# 显示文字：样本包含 **`{etf_filtered['symbol'].n_unique()}` 只 ETF**，日期从 **`{etf_filtered['timestamp'].min():%Y-%m-%d}`** 到 **`{etf_filtered['timestamp'].max():%Y-%m-%d}`**，各基金的日波动率介于 **`{etf_stats['daily_volatility'].min():.2%}`** 与 **`{etf_stats['daily_volatility'].max():.2%}`** 之间。
display(
    Markdown(
        f"The sample covers **{etf_filtered['symbol'].n_unique()} ETFs** from "
        f"**{etf_filtered['timestamp'].min():%Y-%m-%d}** through "
        f"**{etf_filtered['timestamp'].max():%Y-%m-%d}**, and their daily volatilities span "
        f"**{etf_stats['daily_volatility'].min():.2%}** to "
        f"**{etf_stats['daily_volatility'].max():.2%}**."
    )
)

# %% [markdown]
# <a id="part-6-backtest-integration-pattern"></a>
#
# ## 第 6 部分：如何接入回测
#
# `FillExecutor` 在内部使用数量限制器返回的 `ExecutionResult`，取出可成交数量，将带符号冲击对基础价格加一次，再计入滑点，最后生成一个 `Fill`，其中的 `price` 已包含这些调整。限制器结果中的 `adjusted_price` 与 `impact_cost` 仍然是占位字段。为便于教学，下面的辅助函数以类似 `ExecutionResult` 的记录展示从数量限制到计入冲击的中间计算，这与生产执行器的实际返回值不同。

# %% [markdown]
# <a id="expose-limit-plus-impact-arithmetic"></a>
#
# ### 展示数量限制与冲击的计算过程


# %%
def compose_limit_and_impact(
    quantity: float,
    side: str,
    decision_price: float,
    volume: float,
    impact_model: MarketImpactModel,
    max_participation: float,
) -> ExecutionResult:
    # 中文说明
    # 在一条可供检查的记录中展示一次数量限制与冲击计算。
    """Expose one limit-plus-impact calculation in an inspection record."""
    if side not in {"buy", "sell"}:
        raise ValueError("side must be 'buy' or 'sell'")
    if volume <= 0:
        raise ValueError("volume must be positive")

    is_buy = side == "buy"
    limit_result = VolumeParticipationLimit(max_participation=max_participation).calculate(
        abs(quantity), volume, decision_price
    )
    fillable = limit_result.fillable_quantity
    remaining = limit_result.remaining_quantity

    impact = impact_model.calculate(
        quantity=fillable,
        price=decision_price,
        volume=volume,
        is_buy=is_buy,
    )
    adjusted_price = decision_price + impact
    return ExecutionResult(
        fillable_quantity=fillable,
        remaining_quantity=remaining,
        adjusted_price=adjusted_price,
        impact_cost=abs(impact) * fillable,
        participation_rate=limit_result.participation_rate,
    )


# %% [markdown]
# <a id="an-order-book-built-from-the-real-panel"></a>
#
# ### 用真实面板数据构造一组订单
#
# 每只 ETF 对应一笔订单，买卖方向交替，订单股数取该基金自身日均成交量的某个指定倍数。不同基金的成交量相差数个数量级，按参与率确定下单量，才可以横向比较五笔订单。特意让其中两笔超过参与率上限，以便观察部分成交的处理过程。

# %%
order_participations = [0.05, 0.10, 0.15, 0.08, 0.20]
trades_data = [
    (
        row["symbol"],
        row["avg_volume"] * participation,
        "buy" if index % 2 == 0 else "sell",
        row["avg_price"],
        row["avg_volume"],
    )
    for index, (row, participation) in enumerate(
        zip(etf_stats.iter_rows(named=True), order_participations, strict=True)
    )
]
pl.DataFrame(
    trades_data,
    schema=["symbol", "order_shares", "side", "decision_price", "daily_volume"],
    orient="row",
)

# %% [markdown]
# <a id="compare-no-impact-vs-square-root-impact"></a>
#
# ### 比较无冲击与平方根冲击情景

# %%
integration_rows = []
for model_name, impact_model in [
    ("NoImpact", NoImpact()),
    (
        "SquareRootImpact",
        SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY),
    ),
]:
    for symbol, qty, side, decision_price, volume in trades_data:
        result = compose_limit_and_impact(
            qty, side, decision_price, volume, impact_model, MAX_PARTICIPATION
        )
        integration_rows.append(
            {
                "model": model_name,
                "symbol": symbol,
                "side": side,
                "decision_price": decision_price,
                "fillable_qty": result.fillable_quantity,
                "remaining_qty": result.remaining_quantity,
                "is_partial": result.is_partial,
                "adjusted_price": result.adjusted_price,
                "participation_rate": result.participation_rate,
                "total_impact_cost_usd": result.impact_cost,
            }
        )

integration_results = pl.DataFrame(integration_rows)
integration_results

# %% [markdown]
# <a id="verify-partial-fills-and-adverse-direction"></a>
#
# ### 检查部分成交以及价格变动方向是否不利

# %% tags=["results"]
square_root_results = integration_results.filter(pl.col("model") == "SquareRootImpact")
partial_count = square_root_results.filter(pl.col("is_partial")).height
sell_direction_ok = (
    square_root_results.filter(pl.col("side") == "sell")
    .select((pl.col("adjusted_price") < pl.col("decision_price")).all())
    .item()
)
if not sell_direction_ok:
    raise ValueError("A sell order's adjusted price must fall below its decision price")
# 显示文字：**读表：**在 `{MAX_PARTICIPATION:.0%}` 的参与率上限下，**`{square_root_results.height}` 笔订单中有 `{partial_count}` 笔仅部分成交**，余量记录在 `remaining_qty` 中，递延至后续行情柱。在 `NoImpact` 下，每一行的调整价都等于决策价。在平方根模型下，买单价格上升、卖单价格下降，符合所约定的符号方向。
display(
    Markdown(
        f"**Reading the table:** The {MAX_PARTICIPATION:.0%} cap leaves **{partial_count} of "
        f"{square_root_results.height} orders partially filled**, with the unfilled remainder "
        "carried in `remaining_qty` for a later bar. Under `NoImpact` the adjusted price equals "
        "the decision price on every row; under the square-root model it rises for buys and falls "
        "for sells, which is the sign convention working as intended."
    )
)

# %% [markdown]
# <a id="hold-the-coefficient-fixed-and-substitute-realized-volatility"></a>
#
# ### 保持系数固定，代入已实现波动率

# %%
volatility_parameterized_models = {}

for row in etf_stats.iter_rows(named=True):
    symbol = row["symbol"]
    volatility_parameterized_models[symbol] = SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT,
        volatility=row["daily_volatility"],
        adv_factor=1.0,
    )

parameterized_impact_rows = []
for symbol, model in volatility_parameterized_models.items():
    stats = etf_stats.filter(pl.col("symbol") == symbol).row(0, named=True)
    asset_price = stats["avg_price"]
    asset_volume = stats["avg_volume"]
    quantity = asset_volume * PARAMETERIZATION_PARTICIPATION
    impact = model.calculate(quantity, asset_price, asset_volume, is_buy=True)
    parameterized_impact_rows.append(
        {
            "symbol": symbol,
            "daily_volatility": stats["daily_volatility"],
            "impact_per_share_usd": impact,
            "impact_bps": impact / asset_price * 10_000,
        }
    )
parameterized_impact = pl.DataFrame(parameterized_impact_rows).sort("impact_bps")

# %% [markdown]
# <a id="model-implied-impact-mirrors-the-volatility-input"></a>
#
# ### 模型推算的冲击反映输入的波动率
#
# 下方校验直接使用解析公式重新计算同一个量，而不调用库；若两者不符就抛出异常。用第二种方法复现结果，读者就有依据判断库的计算是否可信，否则只能接受库对自身算术的结论。

# %%
expected_bps = (
    IMPACT_COEFFICIENT
    * parameterized_impact["daily_volatility"]
    * np.sqrt(PARAMETERIZATION_PARTICIPATION)
    * 10_000
)
if not np.allclose(parameterized_impact["impact_bps"].to_numpy(), expected_bps.to_numpy()):
    raise ValueError("Library impact disagrees with the closed-form square-root expression")

impact_fig = go.Figure()
impact_fig.add_bar(
    x=parameterized_impact["impact_bps"].to_list(),
    y=parameterized_impact["symbol"].to_list(),
    orientation="h",
    marker_color=COLORS["blue"],
    text=[f"{value:.1f}" for value in parameterized_impact["impact_bps"]],
    textposition="outside",
)
# 显示文字：模型推算的买入冲击（基点）
impact_fig.update_layout(
    title=(
        "Model-implied buy impact per ETF at a fixed participation rate"
        "<br><sup>Trailing 365 days; 5% ADV; illustrative library-default c=0.5</sup>"
    ),
    xaxis_title="Model-implied buy impact (bps)",
    yaxis_title="ETF",
    height=450,
    margin=dict(r=55),
)
impact_fig.update_xaxes(range=[0, parameterized_impact["impact_bps"].max() * 1.18])
# 显示文字：每只 ETF 对应一条横向柱，按模型推算的冲击从低到高排列，并标注基点数值。五只基金中最高值约为最低值的三倍。
show_plotly_with_alt(
    impact_fig,
    "A horizontal bar per ETF of model-implied impact in basis points, sorted ascending and "
    "labelled with its value. The range across the five funds is roughly threefold.",
)

# %% [markdown]
#

# %% tags=["results"]
lowest_impact = parameterized_impact.row(0, named=True)
highest_impact = parameterized_impact.row(-1, named=True)
# 显示文字：**读图：**当系数固定为 `{IMPACT_COEFFICIENT:.1f}`、参与率固定为 `{PARAMETERIZATION_PARTICIPATION:.0%}` 时，模型推算的冲击从 `{lowest_impact['symbol']}` 的 **`{lowest_impact['impact_bps']:.1f}` 个基点**到 `{highest_impact['symbol']}` 的 **`{highest_impact['impact_bps']:.1f}` 个基点**不等。按固定参与率计算基点时，价格与成交量都被约去，因此排序完全取决于五只基金的波动率。这是模型本身的性质，并非从这几只基金得出的实证发现，无论系数取多少都成立。
display(
    Markdown(
        f"**Reading the chart:** With the coefficient held at {IMPACT_COEFFICIENT:.1f} and "
        f"participation fixed at {PARAMETERIZATION_PARTICIPATION:.0%}, modeled impact runs from "
        f"**{lowest_impact['impact_bps']:.1f} bps** for {lowest_impact['symbol']} to "
        f"**{highest_impact['impact_bps']:.1f} bps** for {highest_impact['symbol']}. Price and "
        "volume cancel at a fixed participation rate, so the ordering is the ordering of the five "
        "volatilities and nothing else. That is a property of the model, not a finding about "
        "these funds: it would hold whatever coefficient was chosen."
    )
)

# %% [markdown]
# <a id="part-7-cross-model-impact-at-increasing-order-sizes"></a>
#
# ## 第 7 部分：不同订单规模下的跨模型冲击比较
#
# 参考价与成交量取便于演算的整数，而不是直接取自某只 ETF。这张表考察的是相同参与率下四种模型的估算差异，采用整数价格便于心算核查基点。四列各表示一套假设，订单条件完全相同。在选择一种模型用于回测之前，读者应当对这些差异做压力测试。

# %%
# 比较汇总表
summary_data = []
reference_price = 100.0
reference_volume = 1_000_000.0

test_scenarios = [
    ("Small trade (1% ADV)", 0.01),
    ("Medium trade (5% ADV)", 0.05),
    ("Large trade (10% ADV)", 0.10),
    ("Very large (20% ADV)", 0.20),
]

test_models = {
    "NoImpact": NoImpact(),
    "Linear (0.1)": LinearImpact(coefficient=0.1),
    "SqRt (2% vol)": SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY
    ),
    "Power (0.6)": PowerLawImpact(coefficient=0.1, exponent=0.6),
}

for scenario, participation in test_scenarios:
    row = {"Scenario": scenario}
    qty = reference_volume * participation

    for model_name, model in test_models.items():
        impact = model.calculate(qty, reference_price, reference_volume, is_buy=True)
        impact_bps = impact / reference_price * 10_000
        row[model_name] = f"{impact_bps:.1f} bps"

    summary_data.append(row)

summary_df = pl.DataFrame(summary_data)
summary_df

# %% [markdown]
# **观察结果**：跨模型比较表固定了价格、成交量和参与率，因此各列的水平差异反映了模型假设与参数口径，应通过压力测试考察，不能把它们当成实测执行成本。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **对决策价恰好加一次带符号的冲击。**模型对买单返回正值，对卖单返回负值，因而两种方向都做同一加法。符号出错时，成交价会好于决策价。在相信据此计算的成本之前，先用一笔卖单检查变动方向。
# 2. **指数和系数相互关联，应先在某个参与率上对齐模型，再比较成本水平。**第 3 部分中有两条曲线同为平方根形状，仅因系数口径不同就处在不同的水平。可以选择一个参与率，在该点匹配模型，再比较其余差异。
# 3. **按成交量占比决定订单规模。**各冲击模型的输入、成交量上限的作用对象，都是参与率。不同品种的成交量相差几个数量级时，直接比较股数意义不大，只有参与率才具有可比性。
# 4. **回测必须保留未成交余量。**限制参与率意味着有些订单只能部分成交。回测若仍悄悄按全部成交处理，就等于假定刚刚引入的约束不存在。
# 5. **在系数仍靠假设的模型中代入实测波动率，并不构成校准。**ETF 示例改变一个输入、固定另一个，体现的是模型自身对波动率的敏感度。估计系数需要执行记录，详见 `03_market_impact_calibration`。
# 6. **模型没有记忆，持续性由调用方负责。**每次调用只看到一笔订单。拆成多批执行的母单需要将各笔子单的永久性冲击计入下一笔的参考价。本笔记本自行完成传递。
# 7. **在一个库的结果上继续分析之前，先用另一种方法复算。**第 5 部分用解析式重新计算平方根冲击，若与库的结果不符便抛出异常，使后续分析建立在经过检验的计算之上。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 全文的冲击系数都由假设给定，库的默认值也一样。笔记本中的每个成本水平都随对应系数成比例变化，所有系数都未经实际成交记录拟合。
# - 冲击按日均成交量估算，省略了 `03_market_impact_calibration` 测出的日内变化。在本例中，同一订单以同样的参与率执行，中午与开盘时的成本相同。
# - 第 4 部分对所有子单统一采用固定的冲击持续比例。真实市场的永久性冲击取决于交易透露了多少信息，随着订单和证券而变。
# - 五只 ETF 是从数据集最后一年回溯选出的固定样本，选择的目的是覆盖不同波动率，没有进行抽样。
# - `ExecutionResult.adjusted_price` 和 `impact_cost` 由笔记本自己的辅助函数填入。生产环境的 `FillExecutor` 将冲击计入基础价格，返回 `Fill`；数量限制器自身返回结果中的相关字段属于占位字段。
#
# **下一步**：`07_ml4t_volume_participation` 将这里的参与率上限应用于多根行情柱上的一笔母单，展示其影响。`10_gross_vs_net_performance` 在完整回测中使用这些模型。
#
# **书中位置**：第 18 章第 18.4 节。
