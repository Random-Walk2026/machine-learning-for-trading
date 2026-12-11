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
# <a id="factor-exposure-analysis"></a>
#
# # 因子敞口分析
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 以 Fama-French 因子库中的因子为解释变量进行回归，将投资组合的风险和收益分解为各因子的贡献，
# 跟踪这些因子敞口如何随时间变化，并说明当因子之间存在相关性时，
# 归因结果为何不再唯一。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 估计 CAPM、Fama-French 3 因子模型和 Fama-French 5 因子模型下的因子敞口
# - 计算滚动因子贝塔，识别敞口随时间发生的漂移
# - 将收益分解为各因子的贡献和阿尔法，并使用 HAC 标准误衡量估计的不确定性
# - 通过残差相关性和精度矩阵的稳定性诊断模型设定偏误
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 19 章 §19.2（风险分类）和 §19.5（风险分解）。投资组合的 Fama-French 回归
# 为 §19.5 中关于阿尔法与贝塔的讨论提供了实证依据。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
# 熟悉线性回归和 Fama-French 因子框架。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 将 ETF 投资组合的收益和风险分解为各因子的贡献。
"""Decompose ETF portfolio returns and risk into factor contributions."""

# %%
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import statsmodels.api as sm
from IPython.display import Markdown, display
from ml4t.diagnostic.evaluation import (
    FactorData,
    compute_factor_model,
    compute_return_attribution,
    compute_risk_attribution,
    compute_rolling_exposures,
)
from plotly.subplots import make_subplots
from sklearn.covariance import LedoitWolf

from data import load_etfs, load_ff_factors
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
ROLLING_WINDOW = 252
COVARIANCE_WINDOW = 63
HAC_LAGS = 5
ATTRIBUTION_LAG = 1
RESIDUAL_CORR_THRESHOLD = 0.15

# %% [markdown]
# 各项设置的作用如下：
#
# - `START_DATE` 和 `END_DATE` 界定样本期。样本始于 2008 年危机之后，因此因子敞口
#   反映的是一段长期扩张和一次短暂冲击，并未覆盖完整周期。
# - `ROLLING_WINDOW` 是估计各项滚动敞口所用的窗口，长度约为一个交易年。
#   窗口长度决定了多快能察觉敞口漂移，以及为此要承受多大的估计噪声。
# - `COVARIANCE_WINDOW` 是较短的窗口，用来观察因子之间的联动关系如何变化。
#   对这类变化的跟踪需要比贝塔估计更灵敏。
# - `HAC_LAGS` 是 Newey-West 带宽，决定标准误对多少阶滞后的自相关具有稳健性。
#   日收益率的残差存在一定的自相关，忽略它会使本笔记本中每个 t 统计量的绝对值都偏大。
#   这里所有回归均使用同一带宽，包括通过库函数运行的回归，否则这些函数会根据样本量
#   自行选择带宽。
# - `ATTRIBUTION_LAG` 规定每期收益归因所用的贝塔滞后多少期，确保归因时
#   不会用到根据当期数据估计的系数。
# - `RESIDUAL_CORR_THRESHOLD` 是残差相关性阈值。超过该阈值时，本笔记本便认为这对资产
#   受到因子模型未能捕捉的共同影响。

# %% [markdown]
# <a id="1-load-factor-data"></a>
#
# ## 1. 加载因子数据
#
# 标准因子 Parquet 文件保存了 Ken French 数据库的本地快照，便于复现结果。
# 两组因子数据都经过验证后再对齐。

# %% tags=["results"]
FF3_COLUMNS = ["Mkt-RF", "SMB", "HML", "RF"]
FF5_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
ff3_pl = load_ff_factors("ff3", "daily", START_DATE, END_DATE).sort("timestamp")
ff5_pl = load_ff_factors("ff5", "daily", START_DATE, END_DATE).sort("timestamp")

for name, frame, columns in (
    ("FF3", ff3_pl, FF3_COLUMNS),
    ("FF5", ff5_pl, FF5_COLUMNS),
):
    assert set(["timestamp", *columns]) <= set(frame.columns), f"{name} columns missing"
    assert frame["timestamp"].n_unique() == frame.height, f"{name} timestamps are not unique"
    assert frame.select(pl.all_horizontal(pl.col(columns).is_not_null()).all()).item()

ff3 = ff3_pl.to_pandas().set_index("timestamp")
ff5 = ff5_pl.to_pandas().set_index("timestamp")
ff3.index = pd.to_datetime(ff3.index)
ff5.index = pd.to_datetime(ff5.index)

# 显示文字：已从标准本地因子快照加载 **`{len(ff3):,}` 条 FF3** 和 **`{len(ff5):,}` 条 FF5** 日度观测记录。
display(
    Markdown(
        f"Loaded **{len(ff3):,} FF3** and **{len(ff5):,} FF5** daily observations "
        "from the canonical local factor snapshot."
    )
)

# %% [markdown]
# <a id="2-load-portfolio-data"></a>
#
# ## 2. 加载投资组合数据

# %% tags=["results"]
SYMBOLS = ["SPY", "QQQ", "IWM", "VTV", "VUG"]
etf_filtered = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE).sort(
    ["symbol", "timestamp"]
)
assert etf_filtered.select(pl.len()).item() > 0
assert etf_filtered.n_unique(["symbol", "timestamp"]) == etf_filtered.height
assert etf_filtered.select((pl.col("close") > 0).all()).item()

close_prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .drop_nulls()
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
close_prices.index = pd.to_datetime(close_prices.index)
returns = close_prices.pct_change().dropna()

available_symbols = [symbol for symbol in SYMBOLS if symbol in returns.columns]
missing_symbols = sorted(set(SYMBOLS) - set(available_symbols))
assert not missing_symbols, f"Canonical ETF data is missing requested symbols: {missing_symbols}"
SYMBOLS = available_symbols

common_dates = returns.index.intersection(ff3.index).intersection(ff5.index).sort_values()
returns = returns.loc[common_dates]
ff3_aligned = ff3.loc[common_dates]
ff5_aligned = ff5.loc[common_dates]
assert returns.index.equals(ff3_aligned.index) and returns.index.equals(ff5_aligned.index)
assert not returns.isna().any().any()

# 显示文字：完整观测面板包含 **`{len(common_dates):,}` 个共同观测日**的数据，涵盖 **`{len(SYMBOLS)}` 只 ETF**，日期从 `{common_dates.min().date()}` 至 `{common_dates.max().date()}`。
display(
    Markdown(
        f"The complete-case panel contains **{len(common_dates):,} common daily observations** "
        f"for **{len(SYMBOLS)} ETFs** from {common_dates.min().date()} through "
        f"{common_dates.max().date()}."
    )
)

# %% [markdown]
# <a id="3-capm-single-factor-analysis"></a>
#
# ## 3. CAPM（单因子）分析
#
# $R_i - R_f = \alpha + \beta (R_m - R_f) + \epsilon$


# %%
def capm_regression(
    returns: pd.Series,
    market_excess: pd.Series,
    rf: pd.Series,
) -> dict:
    # 中文说明
    # 执行 CAPM 回归。
    #
    # 返回值：
    #     包含阿尔法、贝塔、R² 和 t 统计量的字典
    """
    Run CAPM regression.

    Returns:
        Dictionary with alpha, beta, R-squared, t-stats
    """
    # 计算超额收益率，并重置索引以便 statsmodels 对齐数据
    excess_returns = (returns - rf).reset_index(drop=True)

    X = sm.add_constant(market_excess.reset_index(drop=True))
    model = sm.OLS(excess_returns, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return {
        "alpha": model.params.iloc[0],
        "alpha_annual": model.params.iloc[0] * 252,
        "alpha_tstat": model.tvalues.iloc[0],
        "beta": model.params.iloc[1],
        "beta_tstat": model.tvalues.iloc[1],
        "r_squared": model.rsquared,
        "resid_std": model.resid.std(),
    }


# %%
capm_results = {}
for symbol in SYMBOLS:
    result = capm_regression(returns[symbol], ff3_aligned["Mkt-RF"], ff3_aligned["RF"])
    capm_results[symbol] = result

capm_table = pd.DataFrame(
    {
        symbol: {
            "alpha_annual_pct": result["alpha_annual"] * 100,
            "alpha_t": result["alpha_tstat"],
            "market_beta": result["beta"],
            "beta_t": result["beta_tstat"],
            "r_squared": result["r_squared"],
        }
        for symbol, result in capm_results.items()
    }
).T.round(3)
capm_table

# %%
highest_capm_beta = max(capm_results, key=lambda symbol: capm_results[symbol]["beta"])
fig = go.Figure(
    data=[
        go.Bar(
            x=list(capm_results.keys()),
            y=[r["beta"] for r in capm_results.values()],
            text=[f"{r['beta']:.2f}" for r in capm_results.values()],
            textposition="outside",
        )
    ]
)

fig.add_hline(
    y=1,
    line_dash="dash",
    line_color=COLORS["neutral"],
)

# 显示文字：`{highest_capm_beta}` 的全样本市场贝塔最高
fig.update_layout(
    title=f"{highest_capm_beta} carries the highest full-sample market beta",
    xaxis_title="ETF",
    yaxis_title="Beta",
    height=400,
)
# 显示文字：柱状图显示单因子回归估计的各只 ETF 的全样本市场贝塔，每根柱子都标有数值，虚线表示贝塔等于一。各柱的数值分布在参考线两侧，都很接近这条线。
show_plotly_with_alt(
    fig,
    "Bars of full-sample market beta per ETF from the single-factor regression, each labelled with its value, against a dashed reference line at a beta of one. The bars sit close to that line on both sides of it.",
)

# %% [markdown]
# <a id="4-fama-french-3-factor-analysis"></a>
#
# ## 4. Fama-French 3 因子分析
#
# $R_i - R_f = \alpha + \beta_{MKT}(R_m - R_f) + \beta_{SMB}(SMB) + \beta_{HML}(HML) + \epsilon$
#
# - **MKT**：市场超额收益率
# - **SMB**：小市值组合减大市值组合的收益率之差（规模因子）
# - **HML**：高账面市值比组合减低账面市值比组合的收益率之差（价值因子）


# %%
def ff3_regression(
    returns: pd.Series,
    factors: pd.DataFrame,
) -> dict:
    # 中文说明
    # 执行 Fama-French 3 因子回归。
    """
    Run Fama-French 3-factor regression.
    """
    # 计算超额收益率，并重置索引以便 statsmodels 对齐数据
    excess_returns = (returns - factors["RF"]).reset_index(drop=True)

    # 因子矩阵
    X = factors[["Mkt-RF", "SMB", "HML"]].reset_index(drop=True)
    X = sm.add_constant(X)

    model = sm.OLS(excess_returns, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return {
        "alpha": model.params["const"],
        "alpha_annual": model.params["const"] * 252,
        "alpha_tstat": model.tvalues["const"],
        "beta_mkt": model.params["Mkt-RF"],
        "beta_smb": model.params["SMB"],
        "beta_hml": model.params["HML"],
        "r_squared": model.rsquared,
        "tstats": dict(model.tvalues),
    }


# %%
ff3_results = {}
for symbol in SYMBOLS:
    result = ff3_regression(returns[symbol], ff3_aligned)
    ff3_results[symbol] = result

ff3_table = pd.DataFrame(
    {
        symbol: {
            "alpha_annual_pct": result["alpha_annual"] * 100,
            "alpha_t": result["alpha_tstat"],
            "Mkt-RF": result["beta_mkt"],
            "SMB": result["beta_smb"],
            "HML": result["beta_hml"],
            "r_squared": result["r_squared"],
        }
        for symbol, result in ff3_results.items()
    }
).T.round(3)
ff3_table

# %%
factor_exposure_df = pd.DataFrame(
    {
        symbol: {"Mkt-RF": result["beta_mkt"], "SMB": result["beta_smb"], "HML": result["beta_hml"]}
        for symbol, result in ff3_results.items()
    }
).T
dominant_style_symbol, dominant_style_factor = (
    factor_exposure_df[["SMB", "HML"]].abs().stack().idxmax()
)

# 显示文字：各项风格敞口中，`{dominant_style_symbol}` 对 `{dominant_style_factor}` 的倾斜最为明显
fig = px.bar(
    factor_exposure_df.reset_index().melt(id_vars="index"),
    x="index",
    y="value",
    color="variable",
    barmode="group",
    title=f"{dominant_style_symbol}'s {dominant_style_factor} tilt dominates style exposure",
    labels={"index": "Asset", "value": "Beta", "variable": "Factor"},
    color_discrete_sequence=ml4t_palette(3, categorical=True),
)
fig.update_layout(height=400)
# 显示文字：分组柱状图显示三因子模型下各只 ETF 的因子载荷。市场因子的载荷占主导，规模和价值因子的载荷则反映出成长型基金与价值型基金方向相反的倾斜。
show_plotly_with_alt(
    fig,
    "Grouped bars of factor loadings per ETF under the three-factor model. Market loadings dominate; the size and value loadings separate the growth and value funds in opposite directions.",
)

# %% [markdown]
# <a id="5-fama-french-5-factor-analysis"></a>
#
# ## 5. Fama-French 5 因子分析
#
# 在原有因子基础上增加两个因子：
# - **RMW**：盈利能力强的组合减盈利能力弱的组合的收益率之差（盈利能力因子）
# - **CMA**：投资保守的组合减投资激进的组合的收益率之差（投资因子）


# %%
def ff5_regression(
    returns: pd.Series,
    factors: pd.DataFrame,
) -> dict:
    # 中文说明
    # 执行 Fama-French 5 因子回归。
    """
    Run Fama-French 5-factor regression.
    """
    # 重置索引以便 statsmodels 对齐数据
    excess_returns = (returns - factors["RF"]).reset_index(drop=True)

    X = factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].reset_index(drop=True)
    X = sm.add_constant(X)

    model = sm.OLS(excess_returns, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return {
        "alpha": model.params["const"],
        "alpha_annual": model.params["const"] * 252,
        "alpha_tstat": model.tvalues["const"],
        "betas": {col: model.params[col] for col in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]},
        "r_squared": model.rsquared,
        "tstats": dict(model.tvalues),
    }


# %%
ff5_results = {}
for symbol in SYMBOLS:
    result = ff5_regression(returns[symbol], ff5_aligned)
    ff5_results[symbol] = result

ff5_table = pd.DataFrame(
    {
        symbol: {
            "alpha_annual_pct": result["alpha_annual"] * 100,
            "alpha_t": result["alpha_tstat"],
            **result["betas"],
            "r_squared": result["r_squared"],
        }
        for symbol, result in ff5_results.items()
    }
).T.round(3)
ff5_table

# %%
# 比较各模型的 R²
r2_comparison = pd.DataFrame(
    {
        symbol: {
            "CAPM": capm_results[symbol]["r_squared"],
            "FF3": ff3_results[symbol]["r_squared"],
            "FF5": ff5_results[symbol]["r_squared"],
        }
        for symbol in SYMBOLS
    }
).T
r2_gain = r2_comparison["FF5"] - r2_comparison["CAPM"]
largest_r2_gain = r2_gain.idxmax()

# 显示文字：增加因子后，`{largest_r2_gain}` 的方差解释比例提升最大
fig = px.bar(
    r2_comparison.reset_index().melt(id_vars="index"),
    x="index",
    y="value",
    color="variable",
    barmode="group",
    title=f"Added factors raise explained variance most for {largest_r2_gain}",
    labels={"index": "Asset", "value": "R²", "variable": "Model"},
    color_discrete_sequence=ml4t_palette(3, categorical=True),
)
fig.update_layout(height=400)
# 显示文字：分组柱状图显示各只 ETF 的回归 R²，每组的三根柱子分别对应单因子、三因子和五因子模型。增加因子后，图中每只基金的 R² 都有所上升，但从三个因子增至五个的提升幅度远小于从一个增至三个的提升幅度。
show_plotly_with_alt(
    fig,
    "Grouped bars of regression R-squared per ETF, one bar each for the single-factor, three-factor and five-factor models. Adding factors raises R-squared for each fund shown, and the gain from three factors to five is small next to the gain from one to three.",
)

# %% [markdown]
# <a id="6-rolling-factor-exposures"></a>
#
# ## 6. 滚动因子敞口
#
# 因子贝塔会随时间变化。滚动分析可以揭示这些变化。


# %%
def rolling_factor_regression(
    returns: pd.Series,
    factors: pd.DataFrame,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    # 中文说明
    # 用过去一个窗口的数据估计因子敞口，并以下一个交易日作为日期标签。
    """Estimate trailing factor exposures and label them at the next session."""
    results = []

    for i in range(window, len(returns)):
        window_returns = returns.iloc[i - window : i]
        window_factors = factors.iloc[i - window : i]

        excess_returns = (window_returns - window_factors["RF"]).reset_index(drop=True)
        X = sm.add_constant(window_factors[["Mkt-RF", "SMB", "HML"]].reset_index(drop=True))

        model = sm.OLS(excess_returns, X).fit()
        results.append(
            {
                "timestamp": returns.index[i],
                "alpha": model.params["const"] * 252,
                "beta_mkt": model.params["Mkt-RF"],
                "beta_smb": model.params["SMB"],
                "beta_hml": model.params["HML"],
            }
        )

    return pd.DataFrame(results).set_index("timestamp")


# %%
# 对 IWM（小盘股 ETF）进行滚动分析
rolling_symbol = "IWM" if "IWM" in SYMBOLS else SYMBOLS[0]
rolling_iwm = rolling_factor_regression(returns[rolling_symbol], ff3_aligned)


# %%
def add_rolling_trace(
    figure: go.Figure,
    series: pd.Series,
    name: str,
    color: str,
    row: int,
    col: int,
) -> None:
    # 中文说明
    # 在子图中添加一条滚动敞口序列。
    """Add one rolling exposure series to a subplot."""
    figure.add_trace(
        go.Scatter(x=series.index, y=series, name=name, line=dict(color=color)),
        row=row,
        col=col,
    )
    figure.add_hline(
        y=1 if name == "Mkt" else 0,
        line_dash="dash",
        line_color=COLORS["neutral"],
        row=row,
        col=col,
    )


# %%
fig = make_subplots(
    rows=2, cols=2, subplot_titles=["Market Beta", "SMB Beta", "HML Beta", "Rolling Alpha"]
)
trace_specs = [
    (rolling_iwm["beta_mkt"], "Mkt", COLORS["blue"], 1, 1),
    (rolling_iwm["beta_smb"], "SMB", COLORS["positive"], 1, 2),
    (rolling_iwm["beta_hml"], "HML", COLORS["copper"], 2, 1),
    (rolling_iwm["alpha"] * 100, "Alpha", COLORS["amber"], 2, 2),
]
for trace_spec in trace_specs:
    add_rolling_trace(fig, *trace_spec)

# 显示文字：按过去 252 个交易日估计的 `{rolling_symbol}` 因子敞口随时间漂移
fig.update_layout(
    title=f"{rolling_symbol}'s trailing 252-session factor exposures drift over time",
    height=600,
    showlegend=False,
)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=2, col=1)
fig.update_xaxes(title_text="Date", row=2, col=2)
fig.update_yaxes(title_text="Beta", row=1, col=1)
fig.update_yaxes(title_text="Beta", row=1, col=2)
fig.update_yaxes(title_text="Beta", row=2, col=1)
# 显示文字：年化阿尔法 (%)
fig.update_yaxes(title_text="Annualized alpha (%)", row=2, col=2)
# 显示文字：各条曲线分别显示一个因子贝塔的滚动估计值如何随时间变化。市场贝塔稳定在一附近，而风格因子的贝塔在样本期内出现漂移和反转。
show_plotly_with_alt(
    fig,
    "Rolling factor betas over time, one line per factor. The market beta is stable near one while the style betas drift and reverse across the sample.",
)

# %% [markdown]
# 比较起点与终点的数值，可以看出图中的敞口漂移
# 对对冲方案设计有何影响。

# %% tags=["results"]
# 显示文字：滚动估计的 HML 贝塔从 **`{rolling_iwm['beta_hml'].iloc[0]:.2f}`** 变为 **`{rolling_iwm['beta_hml'].iloc[-1]:.2f}`**，因此只在期初校准一次的对冲方案无法维持期末的价值倾斜。
display(
    Markdown(
        f"The trailing HML beta moves from **{rolling_iwm['beta_hml'].iloc[0]:.2f}** to "
        f"**{rolling_iwm['beta_hml'].iloc[-1]:.2f}**, so a hedge calibrated once at the start "
        "would not preserve the ending value tilt."
    )
)

# %% [markdown]
# <a id="7-factor-attribution"></a>
#
# ## 7. 因子归因
#
# 将投资组合收益分解为各因子的贡献。
#
# > **注意：这里使用同期的全样本贝塔。** 下面的辅助函数用全样本估计
# > $\beta$，并在每个日期使用同一个 $\beta$。
# > 这种做法适合用来*讲解*加法分解
# > $r_t = \alpha + \beta_{\text{mkt}} f_{\text{mkt},t} + \dots + \varepsilon_t$，
# > 但**不能用于实盘**：未来的贝塔信息泄漏到过去的归因中，
# > 使因子的解释力显得过高。可用于实盘的对应函数
# > `compute_return_attribution` 使用滞后一期或多期的滚动贝塔，
# > 详见 §13 的库 API 示例。


# %%
def factor_attribution(
    returns: pd.Series,
    factors: pd.DataFrame,
) -> pd.DataFrame:
    # 中文说明
    # 将日超额收益率分解为可相加的模型分量。
    """Decompose daily excess return into additive model components."""
    excess_returns = returns - factors["RF"]
    excess_returns_reset = excess_returns.reset_index(drop=True)
    X = sm.add_constant(factors[["Mkt-RF", "SMB", "HML"]].reset_index(drop=True))
    model = sm.OLS(excess_returns_reset, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    # 归因
    alpha_daily = model.params["const"]

    attribution = pd.DataFrame(
        {
            "Excess Return": excess_returns,
            "Alpha": alpha_daily,
            "Mkt Contribution": model.params["Mkt-RF"] * factors["Mkt-RF"],
            "SMB Contribution": model.params["SMB"] * factors["SMB"],
            "HML Contribution": model.params["HML"] * factors["HML"],
            "Residual": model.resid.values,
        },
        index=returns.index,
    )
    component_columns = ["Alpha", "Mkt Contribution", "SMB Contribution", "HML Contribution"]
    np.testing.assert_allclose(
        attribution["Excess Return"],
        attribution[component_columns].sum(axis=1) + attribution["Residual"],
        rtol=0,
        atol=1e-12,
    )

    return attribution


# %%
# 对 SPY 进行收益归因
attribution_symbol = "SPY" if "SPY" in SYMBOLS else SYMBOLS[0]
attribution_spy = factor_attribution(returns[attribution_symbol], ff3_aligned)

# 算术累加保留了回归的加法恒等式。所得序列是以百分点计的累计贡献路径，
# 并非分别按复利计算的投资组合收益路径。
cum_attribution = attribution_spy.cumsum() * 100
cum_attribution["Explained"] = cum_attribution[
    ["Alpha", "Mkt Contribution", "SMB Contribution", "HML Contribution"]
].sum(axis=1)
np.testing.assert_allclose(
    cum_attribution["Excess Return"],
    cum_attribution["Explained"] + cum_attribution["Residual"],
    rtol=0,
    atol=1e-9,
)

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=cum_attribution.index,
        y=cum_attribution["Excess Return"],
        name="Excess return",
        line=dict(color=COLORS["blue"], width=2.5),
    )
)

fig.add_trace(
    go.Scatter(
        x=cum_attribution.index,
        y=cum_attribution["Explained"],
        name="Model-explained",
        line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    )
)
fig.add_trace(
    go.Scatter(
        x=cum_attribution.index,
        y=cum_attribution["Residual"],
        name="Residual",
        line=dict(color=COLORS["copper"], width=1.5),
    )
)

# 显示文字：FF3 模型能跟踪 `{attribution_symbol}` 累计超额收益中的大部分
# 显示文字：日期
# 显示文字：算术累计贡献（百分点）
fig.update_layout(
    title=f"The FF3 model tracks most of {attribution_symbol}'s cumulative excess return",
    xaxis_title="Date",
    yaxis_title="Cumulative arithmetic contribution (percentage points)",
    height=500,
)
# 显示文字：三条曲线显示一只 ETF 在样本期内的累计贡献路径，单位为百分点。超额收益曲线与模型解释部分的曲线同步上升，始终彼此接近，而残差曲线在零附近保持平坦。
show_plotly_with_alt(
    fig,
    "Three cumulative contribution paths for one ETF over the sample, in percentage points. The excess-return line and the model-explained line rise together and stay close to each other, while the residual line runs flat near zero.",
)

# %%
annual_attribution = attribution_spy.mean() * 252 * 100
annual_attribution.to_frame("annualized_pct").round(3)

# %% [markdown]
# <a id="8-portfolio-factor-exposure"></a>
#
# ## 8. 投资组合的因子敞口
#
# 分析多资产投资组合的因子敞口。

# %%
# 定义投资组合
portfolio_weights = {
    "SPY": 0.40,
    "QQQ": 0.20,
    "IWM": 0.15,
    "VTV": 0.15,
    "VUG": 0.10,
}
portfolio_weights = {symbol: portfolio_weights[symbol] for symbol in SYMBOLS}
weight_sum = sum(portfolio_weights.values())
portfolio_weights = {symbol: weight / weight_sum for symbol, weight in portfolio_weights.items()}

# 计算投资组合收益率
portfolio_returns = (returns * pd.Series(portfolio_weights)).sum(axis=1)

# 因子分析
portfolio_ff3 = ff3_regression(portfolio_returns, ff3_aligned)

portfolio_summary = pd.Series(
    {
        "alpha_annual_pct": portfolio_ff3["alpha_annual"] * 100,
        "Mkt-RF": portfolio_ff3["beta_mkt"],
        "SMB": portfolio_ff3["beta_smb"],
        "HML": portfolio_ff3["beta_hml"],
        "r_squared": portfolio_ff3["r_squared"],
    },
    name="portfolio",
).round(4)
portfolio_summary.to_frame()

# %%
# 比较组合回归估计的贝塔与各成分资产贝塔的加权平均值
weighted_mkt = sum(portfolio_weights[s] * ff3_results[s]["beta_mkt"] for s in SYMBOLS)
weighted_smb = sum(portfolio_weights[s] * ff3_results[s]["beta_smb"] for s in SYMBOLS)
weighted_hml = sum(portfolio_weights[s] * ff3_results[s]["beta_hml"] for s in SYMBOLS)

beta_decomp_df = pd.DataFrame(
    {
        "Portfolio": [
            portfolio_ff3.get("beta_mkt", 0),
            portfolio_ff3.get("beta_smb", 0),
            portfolio_ff3.get("beta_hml", 0),
        ],
        "Weighted Avg": [weighted_mkt, weighted_smb, weighted_hml],
    },
    index=["Mkt-RF", "SMB", "HML"],
).round(3)
beta_decomp_df

# %% [markdown]
# <a id="9-attribution-uncertainty"></a>
#
# ## 9. 归因的不确定性
#
# 只要因子载荷或因子平均收益率中有一项估计不够精确，
# 因子年化贡献的点估计就可能产生误导。下文用 delta 法构造区间，
# 综合考虑两个估计量各自的 HAC 标准误。该区间是近似区间，
# 因为计算中省略了两个估计量之间的协方差。这里明确指出这一点，
# 以免给人以精度过高的印象。

# %% [markdown]
# 仅含截距项的 HAC 回归在估计各因子样本均值的标准误时，
# 保留了日度数据的序列依赖性。


# %%
def hac_mean_standard_error(values: pd.Series, maxlags: int = HAC_LAGS) -> float:
    # 中文说明
    # 返回样本均值的 Newey-West 标准误。
    """Return the Newey-West standard error of a sample mean."""
    array = values.to_numpy(dtype=float)
    fit = sm.OLS(array, np.ones((len(array), 1))).fit()
    hac = fit.get_robustcov_results(cov_type="HAC", maxlags=maxlags)
    return float(hac.bse[0])


# %%
excess_returns_port = (portfolio_returns - ff5_aligned["RF"]).reset_index(drop=True)
X_ff5 = sm.add_constant(ff5_aligned[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].reset_index(drop=True))
model_ff5 = sm.OLS(excess_returns_port, X_ff5).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

factor_means = ff5_aligned[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].mean()
factor_names_ff5 = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]

attr_rows = []
for f in factor_names_ff5:
    beta = model_ff5.params[f]
    se_beta = model_ff5.bse[f]
    mean_factor = factor_means[f]
    se_mean_factor = hac_mean_standard_error(ff5_aligned[f])
    contrib = beta * factor_means[f] * 252 * 100
    se_contrib = np.sqrt((mean_factor * se_beta) ** 2 + (beta * se_mean_factor) ** 2) * 252 * 100
    ci_lo = contrib - 1.96 * se_contrib
    ci_hi = contrib + 1.96 * se_contrib
    attr_rows.append(
        {
            "factor": f,
            "contribution_pct": contrib,
            "hac_delta_se_pct": se_contrib,
            "ci_low_pct": ci_lo,
            "ci_high_pct": ci_hi,
            "spans_zero": ci_lo <= 0 <= ci_hi,
        }
    )

attribution_ci_df = pd.DataFrame(attr_rows).round(4)

# %%
informative_factors = attribution_ci_df.loc[~attribution_ci_df["spans_zero"], "factor"].tolist()
fig = go.Figure(
    go.Scatter(
        x=attribution_ci_df["contribution_pct"],
        y=attribution_ci_df["factor"],
        mode="markers",
        marker=dict(color=COLORS["blue"], size=9),
        error_x=dict(
            type="data",
            array=1.96 * attribution_ci_df["hac_delta_se_pct"],
            color=COLORS["neutral"],
            thickness=1.5,
        ),
    )
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：只有部分因子的贡献与零有显著差异
# 显示文字：年化贡献（%，95% 区间）
fig.update_layout(
    title="Only some factor contributions are distinguishable from zero",
    xaxis_title="Annualized contribution (%, 95% interval)",
    yaxis_title="Factor",
    height=400,
)
# 显示文字：每行显示一个因子的点估计及其水平置信区间。市场因子的点估计远在零点右侧，整个区间也位于零点右侧。其余各行的点落在零点附近，区间很窄，在当前刻度下难以与零点区分。
show_plotly_with_alt(
    fig,
    "Point estimates with horizontal confidence intervals, one row per factor. The market row sits well to the right of zero with an interval that clears it; the remaining rows sit on zero with intervals too narrow to separate from it at this scale.",
)

# %% [markdown]
# 这些区间量化了因子载荷和因子平均收益率两项估计的抽样不确定性。
# delta 近似将这两个估计量视为相互独立。
# 如果两者的协方差会实质性地影响决策，
# 则适合使用分块自助法。

# %% [markdown]
# <a id="10-residual-clustering-diagnostic"></a>
#
# ## 10. 残差聚类诊断
#
# 因子模型假定它已捕捉到资产之间所有的共同成分，剩余的残差都是各项资产所特有的。
# 如果两项资产的残差相关，这一假设就不成立：
# 有某种未纳入模型的因素同时影响着这两项资产。
#
# 若一对资产的残差相关系数绝对值超过 `RESIDUAL_CORR_THRESHOLD`，就标记这对资产。
# 这条筛选规则仅用于确定进一步检查的对象，并非统计检验：这里没有与零假设下的分布作比较，
# 而且在这么多资产对中，无论设定什么固定阈值，总会有一些资产对偶然越过它。

# %%
# 计算各项资产的 FF5 回归残差
residuals = {}
for symbol in SYMBOLS:
    excess_ret = (returns[symbol] - ff5_aligned["RF"]).reset_index(drop=True)
    X_reset = sm.add_constant(
        ff5_aligned[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].reset_index(drop=True)
    )
    m = sm.OLS(excess_ret, X_reset).fit()
    residuals[symbol] = m.resid.values

resid_df = pd.DataFrame(residuals)
resid_corr = resid_df.corr()

flagged_pairs = []
for i, s1 in enumerate(SYMBOLS):
    for s2 in SYMBOLS[i + 1 :]:
        rho = resid_corr.loc[s1, s2]
        if abs(rho) > RESIDUAL_CORR_THRESHOLD:
            flagged_pairs.append((s1, s2, rho))

flagged_pairs_df = pd.DataFrame(
    sorted(flagged_pairs, key=lambda row: -abs(row[2])),
    columns=["asset_1", "asset_2", "residual_correlation"],
)
strongest_pair = flagged_pairs_df.iloc[0]

# %%
lower_triangle = np.where(np.tril(np.ones_like(resid_corr, dtype=bool)), resid_corr, np.nan)
heatmap_text = np.full(lower_triangle.shape, "", dtype=object)
visible_cells = np.isfinite(lower_triangle)
heatmap_text[visible_cells] = np.char.mod("%.3f", lower_triangle[visible_cells])
fig = go.Figure(
    data=go.Heatmap(
        z=lower_triangle,
        x=SYMBOLS,
        y=SYMBOLS,
        colorscale=ml4t_diverging(),
        zmin=-1,
        zmax=1,
        zmid=0,
        text=heatmap_text,
        texttemplate="%{text}",
        colorbar=dict(title="Correlation"),
    )
)
# 显示文字：残差相关性揭示了因子模型未能解释的共同成分
fig.update_layout(
    title="Residual correlation shows what the factor model left behind",
    xaxis_title="ETF",
    yaxis_title="ETF",
    height=430,
    width=560,
)
# 显示文字：热力图显示拟合因子模型后各只 ETF 之间的残差相关性，非对角线单元格反映了各因子未能解释的共同成分。
show_plotly_with_alt(
    fig,
    "A heatmap of residual correlations between the ETFs after the factor model, with off-diagonal cells showing what the factors did not absorb.",
)

# %% [markdown]
# 残差相关性表明模型遗漏了某种共同结构，但不足以证明某个特定潜在因子存在。
# 相关系数的正负很重要：忽略这种相关性，既可能高估也可能低估总体风险。
# 因此，下一步是找出经济上的驱动因素，
# 并在样本外进行检验。

# %% [markdown]
# <a id="11-precision-matrix-conditioning"></a>
#
# ## 11. 精度矩阵的数值稳定性
#
# 马氏距离的尖峰混合了两种机制的影响：尾部观测值和协方差估计误差。
# 仅凭尖峰无法判断求逆是否不稳定。
# 协方差矩阵的条件数直接衡量求逆对数值扰动的敏感程度。
# 对每个较短的回溯窗口 `COVARIANCE_WINDOW`，我们都将该窗口的样本协方差矩阵
# 与使用相同数据得到的 Ledoit-Wolf 估计作比较。

# %% [markdown]
# 辅助函数为每个决策日期返回一个条件数。条件数越小，
# 矩阵求逆对微小估计误差的放大作用就越弱。


# %%
def rolling_covariance_condition(
    return_frame: pd.DataFrame,
    window: int = COVARIANCE_WINDOW,
) -> pd.DataFrame:
    # 中文说明
    # 比较同一回溯窗口内样本协方差矩阵与 Ledoit-Wolf 协方差矩阵的条件数。
    """Compare trailing sample and Ledoit-Wolf covariance conditioning."""
    rows = []
    for end in range(window, len(return_frame)):
        trailing = return_frame.iloc[end - window : end].to_numpy()
        sample_covariance = np.cov(trailing, rowvar=False)
        shrinkage_covariance = LedoitWolf().fit(trailing).covariance_
        rows.append(
            {
                "timestamp": return_frame.index[end],
                "sample": np.linalg.cond(sample_covariance),
                "ledoit_wolf": np.linalg.cond(shrinkage_covariance),
            }
        )
    return pd.DataFrame(rows).set_index("timestamp")


# %%
condition_numbers = rolling_covariance_condition(returns[SYMBOLS])
median_sample_condition = condition_numbers["sample"].median()
median_shrinkage_condition = condition_numbers["ledoit_wolf"].median()
condition_reduction = 1 - median_shrinkage_condition / median_sample_condition
assert np.isfinite(condition_numbers.to_numpy()).all()
assert median_shrinkage_condition < median_sample_condition

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=condition_numbers.index,
        y=condition_numbers["sample"],
        name="Sample covariance",
        line=dict(color=COLORS["neutral"], width=1.3),
    )
)
fig.add_trace(
    go.Scatter(
        x=condition_numbers.index,
        y=condition_numbers["ledoit_wolf"],
        name="Ledoit-Wolf",
        line=dict(color=COLORS["blue"], width=2),
    )
)
# 显示文字：收缩估计使协方差矩阵的条件数始终较低
# 显示文字：决策日期
# 显示文字：协方差矩阵条件数（对数刻度）
fig.update_layout(
    title="Shrinkage keeps the covariance matrix better conditioned throughout",
    xaxis_title="Decision date",
    yaxis_title="Covariance condition number (log scale)",
    yaxis_type="log",
    height=430,
)
# 显示文字：两条曲线以对数刻度显示样本协方差矩阵与收缩协方差矩阵的条件数随时间的变化。收缩估计的条件数始终较低，尖峰也远不如样本估计明显。
show_plotly_with_alt(
    fig,
    "Two lines of covariance condition number over time on a log axis, sample against shrunk. The shrunk series is lower and far less spiky throughout.",
)

# %% [markdown]
# 两种估计都只使用此前恰好 63 个交易日的数据。这一比较单独考察矩阵的数值稳定性，
# 避免把每次幅度较大的已实现收益都视为精度矩阵失效。
# 如果收缩估计能持续降低条件数，
# 那么求逆前宜先做收缩。

# %% [markdown]
# <a id="12-factor-rotation-and-attribution-ambiguity"></a>
#
# ## 12. 因子旋转与归因的非唯一性
#
# 当因子之间存在相关性时，归因结果并不唯一：正交基变换可以重新分配各分量的贡献，
# 同时保持拟合收益率不变。
# 采用固定旋转可以避免在同一样本上拟合变换。
# 与中心化的 PCA 得分不同，固定旋转保留了收益归因
# 所需的因子均值信息。

# %%
ff3_factors = ff3_aligned[["Mkt-RF", "SMB", "HML"]].values
rotation_angle = np.deg2rad(35)
rotation_matrix = np.array(
    [
        [np.cos(rotation_angle), -np.sin(rotation_angle), 0.0],
        [np.sin(rotation_angle), np.cos(rotation_angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
)
np.testing.assert_allclose(rotation_matrix.T @ rotation_matrix, np.eye(3), atol=1e-12)
rotated_factors = ff3_factors @ rotation_matrix

excess_port = (portfolio_returns - ff3_aligned["RF"]).reset_index(drop=True)
X_orig = sm.add_constant(pd.DataFrame(ff3_factors, columns=["Mkt-RF", "SMB", "HML"]))
model_orig = sm.OLS(excess_port, X_orig).fit()
X_rot = sm.add_constant(pd.DataFrame(rotated_factors, columns=["Rot-1", "Rot-2", "Rot-3"]))
model_rot = sm.OLS(excess_port, X_rot).fit()

# %%
orig_rows = [
    {
        "basis": "Original",
        "factor": f,
        "beta": model_orig.params[f],
        "contribution_pct": model_orig.params[f] * ff3_aligned[f].mean() * 252 * 100,
    }
    for f in ["Mkt-RF", "SMB", "HML"]
]
rot_rows = [
    {
        "basis": "Rotated",
        "factor": rotated_name,
        "beta": model_rot.params[rotated_name],
        "contribution_pct": (
            model_rot.params[rotated_name] * rotated_factors[:, i].mean() * 252 * 100
        ),
    }
    for i, rotated_name in enumerate(["Rot-1", "Rot-2", "Rot-3"])
]
rotation_compare_raw = pd.DataFrame(orig_rows + rot_rows)
original_total_contribution = rotation_compare_raw.loc[
    rotation_compare_raw["basis"] == "Original", "contribution_pct"
].sum()
rotated_total_contribution = rotation_compare_raw.loc[
    rotation_compare_raw["basis"] == "Rotated", "contribution_pct"
].sum()
np.testing.assert_allclose(model_orig.fittedvalues, model_rot.fittedvalues, rtol=0, atol=1e-12)
np.testing.assert_allclose(
    original_total_contribution,
    rotated_total_contribution,
    rtol=0,
    atol=1e-10,
)
rotation_compare_df = rotation_compare_raw.round(4)

# %%
# 显示文字：因子旋转改变各项贡献的分配，总贡献保持不变
fig = px.bar(
    rotation_compare_df,
    x="factor",
    y="contribution_pct",
    color="basis",
    barmode="group",
    color_discrete_sequence=ml4t_palette(2, categorical=True),
    title="Rotating the factors moves the attribution, not the total",
    labels={
        "factor": "Factor coordinate",
        "contribution_pct": "Annualized contribution (%)",
        "basis": "Basis",
    },
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(height=430)
# 显示文字：分组柱状图按因子坐标显示原始基和旋转基下的年化贡献。各根柱子的高度变化明显，但贡献之和保持不变。
show_plotly_with_alt(
    fig,
    "Grouped bars of annualized contribution by factor coordinate under the original and rotated bases. Individual bars move substantially while their sum is unchanged.",
)

# %% [markdown]
# 两个模型的拟合值和因子总贡献完全相同，但各分量对应的标签不同。
# 因此，归因时必须指明所用的经济因子基，或给出分层归因规则。
# 仅凭坐标标签，无法对业绩作出绝对的解释。

# %% [markdown]
# <a id="13-library-api-ml4t-diagnostic-factor-attribution"></a>
#
# ## 13. 库 API：使用 `ml4t-diagnostic` 进行因子归因
#
# 前面几节使用 statsmodels 手动构建因子模型，以说明其工作原理。
# 在生产环境中，`ml4t-diagnostic` 将同一流程封装为经过测试、可组合使用的 API，
# 内置 HAC 标准误、滞后归因（避免前视偏差）
# 以及基于方差的风险分解功能。
#
# <a id="library-vs-manual-implementation"></a>
#
# ## 库实现与手动实现的比较
#
# | 功能 | 手动实现（上文） | 库实现 |
# |---|---|---|
# | 静态回归 | `sm.OLS` | `compute_factor_model(hac=True)` |
# | 滚动贝塔 | 循环 + 窗口 | `compute_rolling_exposures()` |
# | 收益归因 | `beta × factor_return` | `compute_return_attribution(lag=1)` |
# | 风险分解 | 未演示 | `compute_risk_attribution()` |
# | 标准误 / 置信区间 | 常规 OLS 标准误 | HAC 标准误 + 自助法置信区间 |

# %% [markdown]
# <a id="wrap-existing-factor-data-for-the-library"></a>
#
# ### 将已有因子数据封装为库可用的格式
#
# 我们复用第 1 节加载的 Fama-French 数据，并用
# `FactorData.from_dataframe()` 进行封装。在新建的工作流程中，也可以调用
# `FactorData.from_fama_french("ff3")` 一步完成获取和封装。

# %%
# 使用内存中已有的 pandas FF3 数据构建 Polars DataFrame
ff3_lib_df = pl.from_pandas(ff3_aligned.reset_index()[["timestamp", "Mkt-RF", "SMB", "HML", "RF"]])
ff3_data = FactorData.from_dataframe(ff3_lib_df, rf_column="RF", source="fama_french_ff3")

print(f"FF3 factors: {ff3_data.factor_names}")
# 显示文字：观测数：`{len(ff3_data.returns):,}`
print(f"Observations: {len(ff3_data.returns):,}")

# %% [markdown]
# <a id="static-factor-model-with-hac-standard-errors"></a>
#
# ### 使用 HAC 标准误的静态因子模型
#
# 这里通过库函数执行与前面手动实现完全相同的回归。为使比较只反映实现方式的差异，
# 两种实现都允许设置的参数均显式传入，不采用默认值。
# 这里的带宽使用本笔记本的 `HAC_LAGS`，
# 下面的滚动计算则使用本笔记本的 `ROLLING_WINDOW`。
#
# 如果保留默认设置，库会根据样本量，按 Andrews 规则自行选择带宽。
# 在当前观测数下，所得带宽远大于 `HAC_LAGS`。库还会使用自己的默认滚动窗口，
# 长度为六十三个交易日。这两项默认设置都有依据，但都与前面手动实现的取值不同。
# 因此，按默认设置作比较，就会把观察到的差异
# 归结到错误的原因上。

# %%
port_aligned = portfolio_returns.values

model = compute_factor_model(port_aligned, ff3_data, hac=True, max_lags=HAC_LAGS)

# 显示文字：静态 FF3 模型（HAC 标准误）
print("Static FF3 Model (HAC standard errors)")
# 显示文字：日阿尔法：`{model.alpha:.6f}`  (t=`{model.alpha_t:.2f}`, p=`{model.alpha_p:.3f}`)
print(f"Alpha (daily): {model.alpha:.6f}  (t={model.alpha_t:.2f}, p={model.alpha_p:.3f})")
# 显示文字：年化阿尔法：   `{model.alpha * 252 * 100:.2f}`%
print(f"Alpha (ann):   {model.alpha * 252 * 100:.2f}%")
print(f"R²: {model.r_squared:.4f}  Adj R²: {model.adj_r_squared:.4f}")
print(f"Durbin-Watson: {model.durbin_watson:.2f}")

hac_df = pd.DataFrame(
    {
        "beta": [model.betas[f] for f in model.factor_names],
        "t_stat": [model.beta_ts[f] for f in model.factor_names],
        "p_value": [model.beta_ps[f] for f in model.factor_names],
    },
    index=list(model.factor_names),
).round(4)
hac_df

# %% [markdown]
# <a id="rolling-exposures"></a>
#
# ### 滚动敞口
#
# 可与第 6 节手动实现的滚动窗口作比较。库还提供
# 稳定性诊断（符号一致性、最大单步变化幅度）。

# %%
rolling = compute_rolling_exposures(port_aligned, ff3_data, window=ROLLING_WINDOW)

# 显示文字：`{ROLLING_WINDOW}` 个交易日窗口下的滚动贝塔稳定性
print(f"Rolling beta stability over {ROLLING_WINDOW}-session windows")
# 显示文字：平均 R²：`{rolling.stability.r_squared_mean:.3f}` ± `{rolling.stability.r_squared_std:.3f}`
print(f"Mean R²: {rolling.stability.r_squared_mean:.3f} ± {rolling.stability.r_squared_std:.3f}")

stability_df = pd.DataFrame(
    {
        "beta_std": [rolling.stability.beta_std[f] for f in rolling.factor_names],
        "sign_consistency": [rolling.stability.sign_consistency[f] for f in rolling.factor_names],
        "max_abs_change": [rolling.stability.max_abs_change[f] for f in rolling.factor_names],
    },
    index=list(rolling.factor_names),
).round(4)
stability_df

# %% [markdown]
# <a id="return-attribution-with-lagged-betas"></a>
#
# ### 使用滞后贝塔进行收益归因
#
# 库默认使用 `lag=1`，使当日归因采用前一交易日的贝塔，
# 从而避免朴素手动方法中的前视偏差。

# %% tags=["results"]
attr = compute_return_attribution(
    port_aligned, ff3_data, window=ROLLING_WINDOW, lag=ATTRIBUTION_LAG
)

total_return = attr.cumulative_total[-1] * 100
arithmetic_components = {
    factor: float(np.sum(attr.factor_contributions[factor])) for factor in attr.factor_names
}
arithmetic_components["alpha"] = float(np.sum(attr.alpha_contribution))
arithmetic_components["residual"] = float(np.sum(attr.residual))
arithmetic_total = sum(arithmetic_components.values())
arithmetic_shares = {
    name: value / arithmetic_total * 100 for name, value in arithmetic_components.items()
}
np.testing.assert_allclose(sum(arithmetic_shares.values()), 100, rtol=0, atol=1e-12)
return_attr_df = pd.DataFrame(
    {
        "arithmetic_contribution": arithmetic_components,
        "pct_of_arithmetic_excess_return": arithmetic_shares,
    }
).round(2)
# 显示文字：库函数按滞后归因得到的收益路径复利累计后，**超额收益率为 `{total_return:+.2f}`%**。表中各项占比按算术贡献计算，按定义加总为一。若分别对各因子的贡献计算复利，再比较所得结果，就不再满足这一关系：各期先加总再连乘，与先按分量连乘再加总并不相等，因此各分量独立计算的复利路径无法加总还原投资组合的收益路径。
display(
    Markdown(
        f"The lagged library path compounds to **{total_return:+.2f}% excess return**. "
        "The shares in the table are arithmetic and sum to one by construction. Compounding each "
        "factor's contribution separately and comparing the results would not: products of sums "
        "are not sums of products, so component paths compounded independently do not add back "
        "to the portfolio path."
    )
)
return_attr_df

# %% [markdown]
# <a id="risk-attribution-variance-decomposition"></a>
#
# ### 风险归因（方差分解）
#
# 使用欧拉分解将投资组合总方差分解为各因子的贡献，
# 并采用 Ledoit-Wolf 收缩估计提高协方差矩阵的稳定性。

# %%
risk = compute_risk_attribution(port_aligned, ff3_data, model_result=model)

total_vol = np.sqrt(risk.total_variance) * np.sqrt(252) * 100
factor_vol = np.sqrt(risk.factor_variance) * np.sqrt(252) * 100
idio_vol = np.sqrt(risk.idiosyncratic_variance) * np.sqrt(252) * 100

# 显示文字：总波动率（年化）：         `{total_vol:.2f}`%
print(f"Total vol (ann):         {total_vol:.2f}%")
# 显示文字：因子波动率（年化）：        `{factor_vol:.2f}`%
print(f"Factor vol (ann):        {factor_vol:.2f}%")
# 显示文字：特质波动率（年化）： `{idio_vol:.2f}`%
print(f"Idiosyncratic vol (ann): {idio_vol:.2f}%")

risk_attr_df = pd.DataFrame(
    {
        "pct_of_variance": [risk.factor_contributions_pct[f] * 100 for f in risk.factor_names],
        "mctr": [risk.mctr[f] for f in risk.factor_names],
    },
    index=list(risk.factor_names),
).round(4)
risk_attr_df

# %% [markdown]
# 带宽和窗口一致后，库的静态回归复现了手动回归的结果：
# 系数、标准误和 t 统计量全部相同。这正是两种实现都要运行的原因：
# 值得使用的封装，应当能够用其底层实现来核验。
#
# 上文没有手动实现风险分解，因此库在这一步没有要复现的手动结果。
# 它对因子协方差矩阵应用 Ledoit-Wolf 收缩，将样本估计拉向一个具有特定结构的目标矩阵。
# 由此得到的是另一种估计，
# 并非换一种算法计算同一个估计量。
#
# 库除了方便调用，还处理了手动实现时容易出错的环节：
# 对齐收益率与因子数据，通过滞后处理避免归因中的前视偏差，
# 以及计算自助法置信区间。

# %% [markdown]
# <a id="14-key-takeaways"></a>
#
# ## 14. 要点总结
#
# 以下总结中的数值直接取自运行结果。这样，即使因子数据版本更新，
# 读者看到的结论也不会残留过时的数值。

# %% tags=["results"]
display(
    Markdown(
        f"""
1. **The full-sample FF3 model explains {portfolio_ff3["r_squared"]:.1%} of portfolio-return
   variance**, with annualized alpha of {portfolio_ff3["alpha_annual"] * 100:+.2f}%. This is a
   descriptive fit, not an unbiased performance estimate.
2. **Style controls change apparent alpha.** QQQ alpha moves from
   {capm_results["QQQ"]["alpha_annual"] * 100:+.2f}% under CAPM to
   {ff3_results["QQQ"]["alpha_annual"] * 100:+.2f}% under FF3; IWM moves from
   {capm_results["IWM"]["alpha_annual"] * 100:+.2f}% to
   {ff3_results["IWM"]["alpha_annual"] * 100:+.2f}%.
3. **Residual dependence remains after FF5.** The strongest pair is
   {strongest_pair["asset_1"]}-{strongest_pair["asset_2"]} at
   {strongest_pair["residual_correlation"]:+.3f}, evidence of omitted shared structure rather
   than proof of a named latent factor.
4. **Shrinkage improves invertibility.** Ledoit-Wolf lowers the rolling median condition number
   from {median_sample_condition:.1f} to {median_shrinkage_condition:.1f} on the same trailing
   {COVARIANCE_WINDOW}-session windows.
5. **Attribution depends on the declared basis.** The fixed orthogonal rotation preserves fitted
   returns and total factor contribution while reallocating component labels.
6. **Use lagged rolling exposures for decisions.** The manual full-sample decomposition teaches
   accounting; the library path applies yesterday's rolling betas to today's factor returns.
"""
    )
)

# %% [markdown]
# **上一篇**：`03_position_sizing_mae_mfe` 根据建仓后的价格路径校准头寸风险。
#
# **下一篇**：`05_trade_shap_diagnostics` 从投资组合层面的因子归因转向
# 单笔交易层面的模型诊断。
#
# **对应书中章节**：第 19.5 节详细讨论敞口分解与归因的不确定性。

# %% [markdown]
# ---
# *笔记本：factor_exposure*
# *ML4T 第 3 版 - 第 19 章：风险管理*
