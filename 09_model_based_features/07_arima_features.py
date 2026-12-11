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
# <a id="arima-as-a-feature-extractor"></a>
#
# # 把 ARIMA 用作特征提取器
#
# **第 9 章｜第 9.3 节**
#
# **Docker 镜像**：`ml4t`
#
# ARIMA 通常作为预测模型介绍，以预测是否准确来评价。本篇换一种用途：预测结果只是一个**特征列**，每个交易日一个数，下游模型还会同时读取其他列。因此要检查的重点也改变了。单个预测无需十分准确，但该列必须能在所标日期计算出来、能随时间变化，并且含有其他列尚未提供的信息。
#
# **学习目标**
#
# - 阅读 ACF 与 PACF，提出这一类模型的候选阶数，并在网格内用信息准则核查。
# - 说明为什么多步向前预测会趋于常数，以至于无论模型拟合多好，所得整段预测都不适合作为变化的特征列。
# - 使用在较早样本拟合的参数沿序列滤波，构建会随观测变化的一步预测，并说明其为何符合历史时点要求。
# - 先在单个资产、再在约一百个资产上衡量这列特征的价值，用结果的分布作判断。
#
# **对应书中内容**
#
# 第 9 章第 9.3 节（波动率特征）。
#
# **先修知识**
#
# 平稳性、自相关函数及 Ljung-Box 检验见 `01_visual_diagnostics`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# ARIMA 特征提取：把一步预测用作数据列，交给下游模型。
"""ARIMA as a feature extractor - one-step forecasts as a column, not as an answer."""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.metrics import pooled_ic
from plotly.subplots import make_subplots
from scipy.stats import ConstantInputWarning
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, pacf

from case_studies.utils.temporal import arima_one_step_forecast
from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# statsmodels 每次拟合都会提示日期索引未声明固定频率。交易日不遵循固定的自然日间隔，本例按索引位置建模。相同提示在每个证券上都会重复。
warnings.filterwarnings("ignore", category=ValueWarning, module="statsmodels.tsa.base.tsa_model")
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels.tsa.base.tsa_model")
# 常数预测无法与任何变量计算秩相关。下表有意保留会产生常数预测的阶数，并显示 NaN；每次相应调用都会重复发出提示。
warnings.filterwarnings(
    "ignore", category=ConstantInputWarning, module="ml4t.diagnostic.metrics.ic"
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-01"
TEST_START = "2024-01-01"
MAX_SYMBOLS = 0  # 设为 0 时读取面板中的全部证券
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 用 `TEST_START` 将 ETF 面板划分为两段：前段用于拟合，后段只用于读取结果与评价。先用一只证券说明过程，最后在整个面板上度量，因为一只证券仅代表一次观察。

# %%
DEMONSTRATION_SYMBOL = "SPY"

etfs = (
    load_etfs()
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
)
symbols = etfs["symbol"].unique().sort().to_list()
if MAX_SYMBOLS > 0:
    symbols = symbols[:MAX_SYMBOLS]


def symbol_frame(symbol: str) -> pd.DataFrame:
    # 中文说明
    # 取一个证券的收盘价与收益，按交易日建立 statsmodels 所需的索引。
    """One symbol's closes and returns, indexed by session, as statsmodels wants them."""
    frame = (
        etfs.filter(pl.col("symbol") == symbol)
        .sort("timestamp")
        .with_columns(returns=pl.col("close").pct_change())
        .drop_nulls()
        .select(["timestamp", "close", "returns"])
        .to_pandas()
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.set_index("timestamp")


spy = symbol_frame(DEMONSTRATION_SYMBOL)
split_at = pd.Timestamp(TEST_START)
train, test = spy[spy.index < split_at], spy[spy.index >= split_at]

# 显示文字：面板：`{len(symbols)}` 只证券，`{etfs.height:,}` 行
print(f"Panel: {len(symbols)} symbols, {etfs.height:,} rows")
# 显示文字：`{DEMONSTRATION_SYMBOL}`：训练期共 `{len(train):,}` 个交易日，截至 `{train.index.max().date()}`
print(f"{DEMONSTRATION_SYMBOL}: {len(train):,} training sessions to {train.index.max().date()}")
# 显示文字：`{DEMONSTRATION_SYMBOL}`：测试期共 `{len(test):,}` 个交易日，始于 `{test.index.min().date()}`
print(f"{DEMONSTRATION_SYMBOL}: {len(test):,} test sessions from {test.index.min().date()}")

# %% [markdown]
# <a id="what-the-model-is-fitted-to"></a>
#
# ## 模型拟合到什么数据上？
#
# ARIMA 有三个阶数。**自回归**阶数 $p$ 指纳入多少个过去的序列值；**移动平均**阶数 $q$ 指纳入多少个过去的冲击；**单整**阶数 $d$ 则是在使用前两种成分前需对序列差分几次。正是差分让模型能处理水平游走的序列，也使它常以价格为例介绍。
#
# 这里拟合的是收益率，已是对数价格的一阶差分，因此全程取 $d = 0$。下面用 ADF 检验核实这一设定，背后的原理见 `01_visual_diagnostics`。

# %%
stationarity = pd.DataFrame(
    [
        {
            "series": name,
            "ADF statistic": adfuller(values.dropna(), autolag="AIC")[0],
            "ADF p-value": adfuller(values.dropna(), autolag="AIC")[1],
        }
        for name, values in [("close", spy["close"]), ("returns", spy["returns"])]
    ]
)
display(stationarity)

# %% [markdown]
# <a id="what-the-correlogram-proposes"></a>
#
# ## 相关图建议什么阶数？
#
# 自相关函数可提示移动平均阶数，偏自相关函数可提示自回归阶数；各自衰减进入置信带的位置提供候选阶数。在日收益率上，两者几乎各阶都在带内，因此建议采用很低的阶数，这也初步说明可供建模的依赖很少。

# %%
ACF_LAGS = 20


def correlogram(series: pd.Series, claim: str) -> go.Figure:
    # 中文说明
    # 并排绘出 ACF 和 PACF，并标出相关系数与零无法区分的置信带。
    """ACF and PACF side by side, with the band inside which a bar is indistinguishable from zero."""
    values = series.dropna()
    band = 1.96 / np.sqrt(len(values))

    figure = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
    for column, estimates in enumerate(
        [acf(values, nlags=ACF_LAGS), pacf(values, nlags=ACF_LAGS)], start=1
    ):
        figure.add_trace(
            go.Bar(x=list(range(len(estimates))), y=estimates, marker_color=COLORS["blue"]),
            row=1,
            col=column,
        )
        for edge in (band, -band):
            figure.add_hline(
                y=edge, line_dash="dash", line_color=COLORS["neutral"], row=1, col=column
            )
        # 显示文字：滞后阶数，按交易日计
        figure.update_xaxes(title_text="Lag, sessions", row=1, col=column)
    # 显示文字：相关系数
    figure.update_yaxes(title_text="Correlation", row=1, col=1)
    figure.update_layout(title_text=claim, showlegend=False, height=340)
    return figure


# 显示文字：两幅并排的柱状图展示日收益率零到二十阶的自相关和偏自相关。两者均在零阶等于一，随后都靠近零，大多落在虚线置信带内，只有少数略微超出。
show_plotly_with_alt(
    correlogram(
        spy["returns"],
        f"Daily {DEMONSTRATION_SYMBOL} returns carry almost no linear dependence"
        "<br><sup>Bars inside the dashed band are indistinguishable from zero at the five "
        "percent level</sup>",
    ),
    "Two bar charts side by side, the autocorrelation function and the partial "
    "autocorrelation function of daily returns at lags zero to twenty. Both start at one at "
    "lag zero and then sit close to zero, mostly inside the dashed confidence band, with a "
    "handful of bars reaching just outside it.",
)

# %%
suggestion = analyze_autocorrelation(spy["returns"].dropna().to_numpy())
# 显示文字：相关图建议的阶数：`{suggestion.suggested_arima_order}`
print(f"Order suggested from the correlogram: {suggestion.suggested_arima_order}")

# %% [markdown]
# <a id="why-a-multi-step-forecast-cannot-be-a-feature"></a>
#
# ## 多步预测为什么不适合当作整段特征？
#
# 对测试期最直观的预测方法是先拟合一次，然后让模型向前预测整个测试期那么多步。对于平稳模型，这会产生一列不实用的特征，原因在于模型结构。在没有新观测作为条件时，第 $h$ 步的预测是以最近已知状态为条件的模型期望；对这里的平稳过程，该期望按几何速度趋向无条件均值。仅过几步，预测就几乎都相同。
#
# 收敛速度取决于估出的持续性，不能只由平稳性判断。所以下面同时打印最初与最后的预测、整个测试期预测的离散程度，以及目标收益的离散程度。尺度小本身没有决定性，例如把目标值除以一千仍能完美地给交易日排序。重要的是变化集中在哪里：此处预测几步后不断重复同一数字，少量变化全集中在测试段最初几天，对全段的排序也只能由这几天决定。

# %%
static_fit = ARIMA(train["returns"], order=(1, 0, 0)).fit()
static_forecast = static_fit.forecast(steps=len(test)).to_numpy()

# 显示文字：最初五个预测：`{np.round(static_forecast[:5] * 100, 4)}` 百分比
print(f"First five forecasts: {np.round(static_forecast[:5] * 100, 4)} percent")
# 显示文字：最后五个预测：`{np.round(static_forecast[-5:] * 100, 4)}` 百分比
print(f"Last five forecasts:  {np.round(static_forecast[-5:] * 100, 4)} percent")
# 显示文字：全测试期预测的离散程度：`{static_forecast.std() * 100:.2e}` 百分比
print(f"Spread across the whole test period: {static_forecast.std() * 100:.2e} percent")
# 显示文字：目标收益率的离散程度：`{test['returns'].std() * 100:.4f}` 百分比
print(f"Spread of the returns it is meant to track: {test['returns'].std() * 100:.4f} percent")

# %% [markdown]
# <a id="the-forecast-that-does-vary"></a>
#
# ## 能够变化的预测
#
# 可用的做法是每次只预测一步。每个交易日用截至当天的所有观测作为条件，预测下一期。两种实现都符合时点要求。**滤波**固定训练段估出的参数，向前递推状态，测试观测不会影响参数，只需拟合一次。**扩展窗口重估**则每一步用此前的观测重新拟合，使参数可以跟着数据变化，但每个交易日都要拟合一次。本篇选择滤波，因为每日对约一百个证券重估的成本不小，这种小模型的参数又很少改变；如果序列动态确有实质变化，就有理由支付重估成本。
#
# 统一实现为 `arima_one_step_forecast`。特设辅助函数，是因为两个看似相近的调用有不同用途。`apply(endog, refit=True)` 会在给定数组上重新估计，若传入预测段，就会让各项预测都在自身所在区间拟合。`forecast(h)` 则从数据终点继续向未来预测，并不沿已有序列滤波，所以返回的是请求的步数，而非每行一个结果。辅助函数显式传入 `refit=False`，虽与当前安装版本的默认值相同，随后仍检查参数确实未变。这样上游默认值改变时会明确失败，避免将特征悄然变成样本内拟合。

# %%
full_returns = spy["returns"].to_numpy()
one_step = arima_one_step_forecast(static_fit, full_returns)
one_step_test = one_step[len(train) :]

# 显示文字：测试期一步预测的离散程度：`{one_step_test.std() * 100:.4f}` 百分比
print(
    f"Spread of the one-step forecasts over the test period: {one_step_test.std() * 100:.4f} percent"
)
# 显示文字：多步预测的离散程度，供对照：`{static_forecast.std() * 100:.2e}` 百分比
print(
    f"Spread of the multi-step forecasts, for comparison: {static_forecast.std() * 100:.2e} percent"
)

# %%
figure = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=(
        "The multi-step forecast settles; the one-step forecast tracks",
        "One is a spike, the other has a distribution",
    ),
    vertical_spacing=0.12,
)

sessions = test.index[: min(120, len(test))]
for name, values, color in [
    ("Realized return", test["returns"].to_numpy(), COLORS["neutral"]),
    ("One-step forecast", one_step_test, COLORS["blue"]),
    ("Multi-step forecast", static_forecast, COLORS["copper"]),
]:
    figure.add_trace(
        go.Scatter(x=sessions, y=values[: len(sessions)] * 100, name=name, line=dict(color=color)),
        row=1,
        col=1,
    )

for name, values, color in [
    ("Realized return", test["returns"].to_numpy(), COLORS["neutral"]),
    ("One-step forecast", one_step_test, COLORS["blue"]),
]:
    figure.add_trace(
        go.Histogram(
            x=values * 100, name=name, opacity=0.55, nbinsx=50, marker_color=color, showlegend=False
        ),
        row=2,
        col=1,
    )

figure.update_xaxes(title_text="Session", row=1, col=1)
figure.update_yaxes(title_text="Percent", row=1, col=1)
# 显示文字：日收益率（百分比）
figure.update_xaxes(title_text="Daily return, percent", row=2, col=1)
figure.update_yaxes(title_text="Count", row=2, col=1)
# 显示文字：两种预测中，只有一种能提供随时间变化的特征列
figure.update_layout(
    height=560, barmode="overlay", title_text="Only one of the two forecasts is a column"
)
# 显示文字：上下两幅图。上图将测试期最初几个月的实际日收益率与两种预测对照，多步预测几乎是一条水平线，一步预测会随收益变化，但幅度小得多。下图叠画实际收益与一步预测直方图，后者狭窄得多，中心接近零。
show_plotly_with_alt(
    figure,
    "Two stacked panels. The top draws the realized daily returns against two forecasts "
    "over the first months of the test period: the multi-step forecast is a flat line, "
    "while the one-step forecast moves with the returns at a much smaller amplitude. The "
    "bottom overlays the histogram of realized returns with the histogram of the one-step "
    "forecasts, which is far narrower and centred near zero.",
)

# %% [markdown]
# <a id="choosing-the-order"></a>
#
# ## 选择阶数
#
# 下方网格对一组低阶自回归与移动平均阶数的所有组合逐一拟合，报告**赤池信息准则**（AIC）。该准则以似然评价拟合，同时对每个参数施加惩罚，通常选分数最低的组合。
#
# 网格也记录优化器是否收敛。该提示属于 `ConvergenceWarning`，值得捕获并记录。对未收敛的拟合，准则反映的只是优化器停止处的数值，并非所求最大似然点；将它与已收敛模型比较，二者并非同一口径。

# %%
AR_ORDERS, MA_ORDERS = range(4), range(3)


def fit_recording_convergence(series: pd.Series, order: tuple[int, int, int]):
    # 中文说明
    # 拟合模型并返回优化器的收敛标志，供记录而非零散打印。
    """Fit, and report whether the optimiser said it converged rather than printing it."""
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always", ConvergenceWarning)
        fitted = ARIMA(series, order=order).fit()
    converged = not any(issubclass(entry.category, ConvergenceWarning) for entry in raised)
    return fitted, converged


grid_rows = []
for p in AR_ORDERS:
    for q in MA_ORDERS:
        try:
            fitted, converged = fit_recording_convergence(train["returns"], (p, 0, q))
        except (ValueError, np.linalg.LinAlgError):
            continue
        grid_rows.append(
            {"p": p, "q": q, "AIC": fitted.aic, "BIC": fitted.bic, "converged": converged}
        )

grid = pd.DataFrame(grid_rows).sort_values("AIC")
display(grid.head())
# 显示文字：网格中未收敛的拟合：共 `{len(grid)}` 次，其中 `{(~grid['converged']).sum()}` 次
print(f"Grid fits that did not converge: {(~grid['converged']).sum()} of {len(grid)}")

# %% [markdown]
# <a id="what-each-order-is-worth-as-a-column"></a>
#
# ## 各组阶数产生的特征有多少价值？
#
# 对每个已收敛的组合在训练段重新拟合，然后逐步对全序列滤波，最后在测试段用该特征与其目标收益比较。这里的**信息系数**取两者的秩相关。
#
# 在接受评分的交易日里，预测列必须有一定变化，秩相关才有解释价值。多步预测仅最初几日不同，之后一直重复，即使算出相关系数，也完全依赖测试初期的少数观测。因此不将其列出。

# %%
scored_rows = []
for row in grid.itertuples():
    if not row.converged:
        continue
    order = (row.p, 0, row.q)
    try:
        fitted, _ = fit_recording_convergence(train["returns"], order)
        column = arima_one_step_forecast(fitted, full_returns)[len(train) :]
    except (ValueError, np.linalg.LinAlgError):
        continue
    scored_rows.append(
        {
            "order": f"ARIMA{order}",
            "AIC": row.AIC,
            "information coefficient": pooled_ic(column, test["returns"].to_numpy()),
            "RMSE": float(np.sqrt(np.mean((test["returns"].to_numpy() - column) ** 2))),
        }
    )

scored = pd.DataFrame(scored_rows).sort_values("information coefficient", ascending=False)
display(scored)

# %%
lowest_aic = scored.loc[scored["AIC"].idxmin()]
highest_ic = scored.iloc[0]
# 显示文字：AIC 最低：`{lowest_aic['order']}`，IC 为 `{lowest_aic['information coefficient']:+.4f}`
print(
    f"Lowest AIC:                  {lowest_aic['order']}, IC {lowest_aic['information coefficient']:+.4f}"
)
# 显示文字：信息系数最高：`{highest_ic['order']}`，IC 为 `{highest_ic['information coefficient']:+.4f}`
print(
    f"Highest information coefficient: {highest_ic['order']}, IC {highest_ic['information coefficient']:+.4f}"
)
# 显示文字：各组阶数的 RMSE 范围：从 `{scored['RMSE'].min():.6f}` 到 `{scored['RMSE'].max():.6f}`
print(f"RMSE across every order spans {scored['RMSE'].min():.6f} to {scored['RMSE'].max():.6f}")

# %% [markdown]
# 两个标准不必一致。信息准则按似然评价训练段上的拟合；信息系数按排序评价测试段上的特征。模型可能因更贴近训练期噪声而在前者胜出，却在从未见过的时期输掉后者。本例用准则选模型，用系数报告结果，保持两者分工。若反过来按信息系数选，就变成用所报告的测试段选模型。
#
# 第三项值得看的是 RMSE，结论最鲜明。各预测相对目标收益都很小，平方误差主要由收益本身决定，几乎分辨不出谁产生了预测。RMSE 最低的阶数组合完全没有动态，预测为常数；当目标几乎全是噪声时，不预测变化反而错得最少。常数的秩相关无定义，故此组合也没有信息系数。按 RMSE 排名，主要在衡量测试期的收益方差。

# %% [markdown]
# <a id="across-the-panel"></a>
#
# ## 扩展到整个面板
#
# 对一只证券做一次划分，只会得到一个信息系数。将同一构造用于每只证券，便能看到系数的分布，由它来判断该列是否携带信息。
#
# 各证券使用自己的训练段拟合，并沿自己的序列滤波，因此无论历史长短，都采用相同处理原则。

# %%
PANEL_ORDER = (1, 0, 0)
MINIMUM_SESSIONS = 252


def one_step_column(symbol: str) -> dict:
    # 中文说明
    # 在训练段拟合，在整条序列滤波，在测试段评分。
    """Fit on the training block, filter across the whole series, score the test block."""
    frame = symbol_frame(symbol)
    if len(frame) < MINIMUM_SESSIONS:
        return {"symbol": symbol, "status": "too short", "information coefficient": np.nan}

    symbol_train = frame[frame.index < split_at]
    symbol_test = frame[frame.index >= split_at]
    if len(symbol_train) < 100 or len(symbol_test) < 10:
        return {"symbol": symbol, "status": "split too small", "information coefficient": np.nan}

    try:
        fitted, converged = fit_recording_convergence(symbol_train["returns"], PANEL_ORDER)
        column = arima_one_step_forecast(fitted, frame["returns"].to_numpy())
    except (ValueError, np.linalg.LinAlgError) as failure:
        return {
            "symbol": symbol,
            "status": type(failure).__name__,
            "information coefficient": np.nan,
        }

    return {
        "symbol": symbol,
        "status": "scored",
        "converged": converged,
        "test sessions": len(symbol_test),
        "information coefficient": pooled_ic(
            column[len(symbol_train) :], symbol_test["returns"].to_numpy()
        ),
    }


panel = pd.DataFrame([one_step_column(symbol) for symbol in symbols])
scored_panel = panel[panel["status"] == "scored"]

# 显示文字：已评分证券数：共 `{len(panel)}` 只，其中 `{len(scored_panel)}` 只有评分
print(f"Symbols scored: {len(scored_panel)} of {len(panel)}")
# 显示文字：优化器未收敛的拟合数：`{(~scored_panel['converged']).sum()}`
print(f"Fits whose optimiser did not converge: {(~scored_panel['converged']).sum()}")
# 显示文字：面板信息系数：中位数 `{scored_panel['information coefficient'].median():+.4f}`，四分位区间 `{scored_panel['information coefficient'].quantile(0.25):+.4f}` 至 `{scored_panel['information coefficient'].quantile(0.75):+.4f}`
print(
    "Information coefficient across the panel: "
    f"median {scored_panel['information coefficient'].median():+.4f}, "
    f"quartiles {scored_panel['information coefficient'].quantile(0.25):+.4f} "
    f"to {scored_panel['information coefficient'].quantile(0.75):+.4f}"
)
# 显示文字：大于零的占比：`{(scored_panel['information coefficient'] > 0).mean():.1%}`
print(f"Share above zero: {(scored_panel['information coefficient'] > 0).mean():.1%}")
# 显示文字：按收敛与否分组的中位数：
print(
    "Median by convergence: "
    + ", ".join(
        f"{'converged' if converged else 'did not converge'} "
        f"{group['information coefficient'].median():+.4f} ({len(group)} symbols)"
        for converged, group in scored_panel.groupby("converged")
    )
)

# %%
figure = go.Figure(
    go.Histogram(x=scored_panel["information coefficient"], nbinsx=30, marker_color=COLORS["blue"])
)
figure.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：阶数为 `{PANEL_ORDER}` 时，各证券预测的信息系数分布在零两侧
# 显示文字：测试段上的信息系数
figure.update_layout(
    title_text=f"The panel's forecasts straddle zero at order {PANEL_ORDER}",
    xaxis_title="Information coefficient over the test block",
    yaxis_title="Symbols",
    height=340,
)
# 显示文字：直方图展示面板中各个已评分证券的信息系数，以虚线标零。分布较宽，中心靠近零线，零两侧都有证券，没有与零清楚分离。有一只证券远在其余观测右侧。
show_plotly_with_alt(
    figure,
    "A histogram of the information coefficient across every scored symbol in the panel, "
    "with a dashed line at zero. The distribution is broad and centred close to the line, "
    "with symbols on both sides and no clear separation from zero, and one symbol far out "
    "to the right of the rest.",
)

# %% [markdown]
# 这处分布比一只证券的数字更有参考价值。上下四分位数跨过零，中位数略大于零，说明该列对方向只有微弱且不稳定的信息，不能简单断言毫无用处或已经可用。前面那只证券的结果只是这段分布中的一个观测。
#
# 不能把大于零的比例当成一百张独立选票。这些 ETF 的投资范围重叠，收益高度相关，预测误差也同样相关。这一比例背后独立观测的数量远小于证券数，本篇并未检验究竟小多少。
#
# 要相信分布前还要看收敛情况。约六分之一的拟合在优化器尚未报告收敛时停止，参数对应停止位置，未必在最大值处。这些拟合仍包含在分布中。把收敛与未收敛组的中位数并列，是一个简便的敏感性检查。这里两者确实不同，未收敛组更接近零，因此总体数字受到未达到最优值的拟合牵动。仍保留它们，因为若删掉就会按优化器拟合该证券是否容易来筛选面板，而这不是市场性质。应同时报告两个中位数。
#
# 两种收益特性解释了结果。其一，这类模型能读取的线性依赖在日收益中几乎不存在，开头的相关图已说明。其二，收益方差随时间变动，而当前模型假定它不变。因此模型正好在日收益最有可预测性的维度上设定有误。`08_garch_volatility` 会专门对这个维度建模。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 构建方式 | 是否只用当时及此前信息 |
# |---|---|---|
# | 一步预测 | 在训练段拟合，随后逐期沿序列滤波 | 是 |
# | 拟合阶数 | 仅依据训练段在网格中选取 AIC 最低的组合 | 是 |
# | 残差 | 实际收益减去一步预测值，是后续波动率模型的输入 | 是 |
#
# 多步预测有意不列入。最初几步之后它就反复给出同一数字，按测试段得到的分数只依赖最初几天。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **作为特征的预测列须在评分区间内发生变化。** 此处平稳模型的多步预测在若干步内趋向无条件均值，因此无论模型精度如何，绝大部分交易日都输出相同的数值。
# 2. **向前一步规定的是期限，参数如何更新另有选择。** 固定参数滤波与扩展窗口重估都可以遵守历史时点要求，差别在成本及参数是否随数据改变。若拟合窗口包含正在预测的值，就出现前视，例如对预测段使用 `apply(endog, refit=True)`，或在全样本上拟合。
# 3. **信息准则与信息系数在不同区间衡量不同性质**，一个模型能在其中一个标准领先，在另一个落后。用只读训练段的信息准则选择，报告测试段的信息系数。
# 4. **保留收敛警告。** 未收敛结果的信息准则与已收敛结果并不直接可比。捕获警告并写成网格中的一列，才能在解读比较时看到。
# 5. **一只证券只是一次观察。** 面板的信息系数横跨零两侧才是整体发现，单只证券的数据只是这个范围里的一点。
#
# **已知限制。** 只在一个日期划分一次，无法分清结果来自模型还是特定测试期。面板证券的实际持仓重叠，因此约一百个结果远非一百个独立观测。此外，本篇拟合的是收益的均值，恰是收益序列中最难预测的部分。把同类方法用于波动率代理，行为会明显不同，这也是下一本笔记本的主题。
#
# **下一步**：`08_garch_volatility` 对本篇假定不变的方差建模。
