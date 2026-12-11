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
# <a id="options-greeks-from-theory-to-computation"></a>
#
# # 期权希腊字母：从理论到计算
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 从基本原理推导 Black-Scholes 定价公式和希腊字母，通过求根计算隐含波动率，并用 AlgoSeek 期权数据集中供应商提供的数值验证计算结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 实现 Black-Scholes 看涨和看跌期权定价，并验证看跌-看涨平价关系。
# - 使用 Brent 法数值求解隐含波动率。
# - 编程计算全部五个希腊字母（Delta、Gamma、Vega、Theta、Rho），并绘图展示它们如何随期权价内外程度和剩余期限变化。
# - 量化自行计算的希腊字母与供应商计算值之间的残差，并解释残差的来源。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §2.2“各资产类别的市场数据概览”中的衍生品部分。
#
# <a id="prerequisites"></a>
#
# ## 前置要求
#
# - 基础微积分（偏导数）和标准正态分布。
# - `07_sp500_options_eda` 中介绍的期权术语。
# - 位于 `$ML4T_DATA_PATH/equities/market/sp500/options_eda/` 的 AlgoSeek 标普 500 期权探索性数据分析用 Parquet 文件。

# %%
# 中文说明
# 期权希腊字母——Black-Scholes 定价、隐含波动率（IV）计算及希腊字母验证。
"""Options Greeks — Black-Scholes pricing, IV computation, and Greeks validation."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import brentq

from data import load_macro, load_sp500_options_eda
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数声明
#
# 验证部分采用随机抽样，而非直接读取排在最前面的若干行，因此随机种子与样本量一并声明。对这个文件使用 `head(n)` 只会返回一个交易日的数据，后文将说明这一点对验证结果的影响。
#
# 这里不设固定的无风险利率。2020 年，一年期美国国债收益率下降了一个多百分点，因此任何单一数值在一年中的大部分时间都不准确。验证部分按日期读取利率，并打印其取值范围。

# %% tags=["parameters"]
N_GREEKS_VALIDATE = 2000  # 为比较希腊字母而抽取的期权数量
N_IV_VALIDATE = 200  # 为比较隐含波动率反推结果而抽取的期权数量
SAMPLE_SEED = 42

# 第 2 至 4 节绘制希腊字母变化曲线所用的示例标的价格。这些图展示的是公式给出的关系，而非实际数据，因此选用整数价格以便阅读。
DEMO_SPOT = 100.0

# 保留这个固定利率，仅用于在验证时量化使用固定利率带来的误差。
FLAT_RATE_FOR_COMPARISON = 0.015

# %% [markdown]
# <a id="1-the-black-scholes-framework"></a>
#
# ## 1. Black-Scholes 框架
#
# Black-Scholes 模型（1973）在特定假设下给出了欧式期权价格的闭式解。理解这些假设对从业者至关重要，因为模型的局限性可以解释现实中的许多定价现象。
#
# <a id="model-assumptions"></a>
#
# ### 模型假设
#
# | 假设 | 实际情况 | 影响 |
# |------------|---------|-------------|
# | 收益率服从对数正态分布 | 实际分布存在厚尾 | 低估尾部风险的价格 |
# | 波动率恒定 | 波动率随时间变化 | 需要重新估计 σ |
# | 不派息 | 股票会派息 | 使用考虑股息的模型 |
# | 无交易成本 | 交易有成本 | 希腊字母对小头寸的实用性较低 |
# | 连续交易 | 市场会休市 | 周末或隔夜可能出现价格跳空 |
# | 欧式行权 | 许多期权是美式期权 | 忽略提前行权溢价 |
# | 无风险利率恒定 | 利率会变化 | 使用与期限匹配的利率 |
#
# 尽管存在这些局限，Black-Scholes 仍是波动率报价和计算希腊字母的行业标准。在大多数实际应用中，模型易于求解的优点超过了其理论上的不足。

# %% [markdown]
# <a id="the-black-scholes-formula"></a>
#
# ### Black-Scholes 公式
#
# 欧式看涨期权的价格为：
#
# $$C = S \cdot N(d_1) - K \cdot e^{-rT} \cdot N(d_2)$$
#
# 欧式看跌期权的价格为：
#
# $$P = K \cdot e^{-rT} \cdot N(-d_2) - S \cdot N(-d_1)$$
#
# 其中：
# - $S$ = 当前股价
# - $K$ = 行权价
# - $T$ = 剩余期限（以年计）
# - $r$ = 无风险利率
# - $\sigma$ = 波动率（对数收益率的年化标准差）
# - $N(\cdot)$ = 标准正态分布的累积分布函数
#
# $d_1$ 和 $d_2$ 分别为：
#
# $$d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}$$
#
# $$d_2 = d_1 - \sigma\sqrt{T}$$


# %%
# 计算 d1 和 d2 的辅助函数（两者紧密关联，每个函数的行数 <=5）
def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    # 中文说明
    # 计算 Black-Scholes 公式中的参数 d1。
    """Compute d1 parameter for Black-Scholes formula."""
    return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    # 中文说明
    # 计算参数 d2：d2 = d1 - sigma * sqrt(T)。
    """Compute d2 parameter: d2 = d1 - sigma * sqrt(T)."""
    return d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


# %% [markdown]
# <a id="call-pricing"></a>
#
# ### 看涨期权定价


# %%
def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    # 中文说明
    # 欧式看涨期权的 Black-Scholes 价格。
    """Black-Scholes price for a European call option."""
    if T <= 0:
        return max(S - K, 0)  # 到期时的内在价值
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)
    return S * stats.norm.cdf(d_1) - K * np.exp(-r * T) * stats.norm.cdf(d_2)


# %% [markdown]
# <a id="put-pricing"></a>
#
# ### 看跌期权定价


# %%
def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    # 中文说明
    # 欧式看跌期权的 Black-Scholes 价格。
    """Black-Scholes price for a European put option."""
    if T <= 0:
        return max(K - S, 0)  # 到期时的内在价值
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * stats.norm.cdf(-d_2) - S * stats.norm.cdf(-d_1)


# %% [markdown]
# <a id="unified-pricing-function"></a>
#
# ### 统一定价函数


# %%
def bs_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    # 中文说明
    # 看涨或看跌期权的 Black-Scholes 价格。
    """Black-Scholes option price (call or put)."""
    if option_type.lower() == "call":
        return bs_call_price(S, K, T, r, sigma)
    else:
        return bs_put_price(S, K, T, r, sigma)


# %% [markdown]
# <a id="verify-put-call-parity"></a>
#
# ### 验证看跌-看涨平价关系
#
# 欧式期权必须满足以下基本关系：
#
# $$C - P = S - K \cdot e^{-rT}$$
#
# 我们可以用这个关系对定价代码做基本校验。

# %%
# 测试参数
S, K, T, r, sigma = 100, 100, 0.25, 0.05, 0.20

call_price = bs_call_price(S, K, T, r, sigma)
put_price = bs_put_price(S, K, T, r, sigma)

# 看跌-看涨平价检验
lhs = call_price - put_price
rhs = S - K * np.exp(-r * T)

# 显示文字：=== Black-Scholes 实现测试 ===
print("=== Black-Scholes Implementation Test ===")
# 显示文字：参数：S=`{S}`, K=`{K}`, T=`{T}`, r=`{r}`, σ=`{sigma}`
print(f"Parameters: S={S}, K={K}, T={T}, r={r}, σ={sigma}")
# 显示文字：看涨期权价格： $`{call_price:.4f}`
print(f"\nCall price: ${call_price:.4f}")
# 显示文字：看跌期权价格：  $`{put_price:.4f}`
print(f"Put price:  ${put_price:.4f}")
print("\nPut-Call Parity Check:")
print(f"  C - P = {lhs:.6f}")
print(f"  S - Ke^(-rT) = {rhs:.6f}")
print(f"  Difference: {abs(lhs - rhs):.2e}")

# %% [markdown]
# <a id="2-implied-volatility-computation"></a>
#
# ## 2. 隐含波动率的计算
#
# 将某个波动率代入 Black-Scholes 公式，如果得到的正是观察到的市场价格，这个波动率就是隐含波动率（IV）。由于没有闭式解，我们必须用数值方法求解：
#
# $$\text{Find } \sigma^* \text{ such that } BS(S, K, T, r, \sigma^*) = P_{market}$$
#
# 我们将使用 Brent 法（一种稳健的求根算法）求解。


# %%
def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    bounds: tuple = (0.001, 5.0),
) -> float | None:
    # 中文说明
    # 使用 Brent 法计算隐含波动率。
    #
    # 返回使 Black-Scholes 价格等于 market_price 的波动率，求解失败时返回 None。
    """Compute implied volatility using Brent's method.

    Returns the volatility that makes BS price equal market_price, or None.
    """
    if T <= 0:
        return None

    # 定义目标函数：BS_price(sigma) - market_price = 0
    def objective(sigma):
        return bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        # 检查给定区间内是否有解
        f_low = objective(bounds[0])
        f_high = objective(bounds[1])

        if f_low * f_high > 0:
            # 两端函数值同号，区间内无解
            return None

        # 使用 Brent 法求根
        iv = brentq(objective, bounds[0], bounds[1], xtol=1e-8)
        return iv

    except (ValueError, RuntimeError):
        return None


# %%
# 测试隐含波动率计算
test_vol = 0.25
test_call_price = bs_call_price(S, K, T, r, test_vol)

recovered_iv = implied_volatility(test_call_price, S, K, T, r, "call")

# 显示文字：=== 隐含波动率测试 ===
print("=== Implied Volatility Test ===")
# 显示文字：原始波动率：`{test_vol:.4f}`
print(f"Original volatility: {test_vol:.4f}")
# 显示文字：算出的看涨期权价格：$`{test_call_price:.4f}`
print(f"Generated call price: ${test_call_price:.4f}")
# 显示文字：反推出的隐含波动率：`{recovered_iv:.4f}`
print(f"Recovered IV: {recovered_iv:.4f}")
# 显示文字：误差：`{abs(test_vol - recovered_iv):.2e}`
print(f"Error: {abs(test_vol - recovered_iv):.2e}")

# %% [markdown]
# <a id="3-the-greeks-measuring-option-sensitivities"></a>
#
# ## 3. 希腊字母：衡量期权的敏感度
#
# 希腊字母衡量期权价格如何随不同输入变量变化。
# 它们在以下方面至关重要：
# - **对冲**：抵消不希望承担的风险敞口
# - **风险管理**：了解投资组合对各因素的敏感度
# - **交易**：识别定价有误的期权
#
# <a id="summary-of-greeks"></a>
#
# ### 希腊字母概览
#
# | 希腊字母 | 符号 | 度量 | 公式 |
# |-------|--------|----------|---------|
# | Delta | $\Delta$ | ∂V/∂S | 期权价格对标的价格的敏感度 |
# | Gamma | $\Gamma$ | ∂²V/∂S² | Delta 对标的价格的敏感度 |
# | Vega | $\mathcal{V}$ | ∂V/∂σ | 期权价格对波动率的敏感度 |
# | Theta | $\Theta$ | ∂V/∂t | 期权价格对时间的敏感度（时间衰减） |
# | Rho | $\rho$ | ∂V/∂r | 期权价格对利率的敏感度 |

# %% [markdown]
# ### Delta ($\Delta$)
#
# Delta 衡量期权价格相对于标的价格的变化率：
#
# $$\Delta_{call} = N(d_1)$$
# $$\Delta_{put} = N(d_1) - 1 = -N(-d_1)$$
#
# **解读**：
# - 看涨期权的 Delta 介于 0 和 1 之间
# - 看跌期权的 Delta 介于 -1 和 0 之间
# - 平值期权的 Delta 绝对值接近二分之一
# - Delta 的大小也可用于近似估计期权到期时为实值的概率


# %%
def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    # 中文说明
    # 计算 Black-Scholes 模型的 Delta。
    """Compute Black-Scholes delta."""
    if T <= 0:
        if option_type.lower() == "call":
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0

    d_1 = d1(S, K, T, r, sigma)

    if option_type.lower() == "call":
        return stats.norm.cdf(d_1)
    else:
        return stats.norm.cdf(d_1) - 1


# %% [markdown]
# ### Gamma ($\Gamma$)
#
# Gamma 衡量 Delta 相对于标的价格的变化率（即期权价格的“加速度”）：
#
# $$\Gamma = \frac{N'(d_1)}{S \sigma \sqrt{T}}$$
#
# 其中，$N'(x)$ 是标准正态分布的概率密度函数。
#
# **解读**：
# - 临近到期的平值期权 Gamma 最高
# - 根据看跌-看涨平价关系，看涨和看跌期权的 Gamma 相同
# - Gamma 高 = Delta 变化快 = 对冲难度大


# %%
def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    # 中文说明
    # 计算 Black-Scholes 模型的 Gamma（看涨和看跌期权相同）。
    """
    Compute Black-Scholes gamma (same for calls and puts).
    """
    if T <= 0:
        return 0.0

    d_1 = d1(S, K, T, r, sigma)
    return stats.norm.pdf(d_1) / (S * sigma * np.sqrt(T))


# %% [markdown]
# ### Vega ($\mathcal{V}$)
#
# Vega 衡量期权价格对隐含波动率的敏感度：
#
# $$\mathcal{V} = S \sqrt{T} \cdot N'(d_1)$$
#
# **解读**：
# - 通常按波动率每变动一个百分点报价（将公式结果除以一百）
# - 剩余期限较长的平值期权 Vega 最高
# - 看涨和看跌期权的 Vega 相同


# %%
def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    # 中文说明
    # 计算 Black-Scholes 模型的 Vega。
    # 返回波动率每变动 1 个单位（100%）对应的 Vega。
    # 除以 100 可得波动率每变动 1%（一个百分点）对应的 Vega。
    """
    Compute Black-Scholes vega.
    Returns vega per 1 point (100%) change in volatility.
    Divide by 100 for vega per 1% change.
    """
    if T <= 0:
        return 0.0

    d_1 = d1(S, K, T, r, sigma)
    return S * np.sqrt(T) * stats.norm.pdf(d_1)


# %% [markdown]
# ### Theta ($\Theta$)
#
# Theta 衡量时间衰减，即期权价值如何随时间推移而减少：
#
# $$\Theta_{call} = -\frac{S \sigma N'(d_1)}{2\sqrt{T}} - rKe^{-rT}N(d_2)$$
#
# $$\Theta_{put} = -\frac{S \sigma N'(d_1)}{2\sqrt{T}} + rKe^{-rT}N(-d_2)$$
#
# **解读**：
# - Theta 通常为负（期权价值随时间推移而减少）
# - 越接近到期，时间衰减越快
# - 深度实值看跌期权的 Theta 可能为正


# %%
def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    # 中文说明
    # 计算 Black-Scholes 模型的 Theta（按年计）。
    # 除以 365 可得每日 Theta。
    """
    Compute Black-Scholes theta (per year).
    Divide by 365 for daily theta.
    """
    if T <= 0:
        return 0.0

    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)

    term1 = -S * sigma * stats.norm.pdf(d_1) / (2 * np.sqrt(T))

    if option_type.lower() == "call":
        term2 = -r * K * np.exp(-r * T) * stats.norm.cdf(d_2)
    else:
        term2 = r * K * np.exp(-r * T) * stats.norm.cdf(-d_2)

    return term1 + term2


# %% [markdown]
# ### Rho ($\rho$)
#
# Rho 衡量期权价格对利率的敏感度：
#
# $$\rho_{call} = KTe^{-rT}N(d_2)$$
# $$\rho_{put} = -KTe^{-rT}N(-d_2)$$
#
# **解读**：
# - 对短期期权而言，Rho 的重要性较低
# - 利率上升有利于看涨期权，不利于看跌期权
# - Rho 往往是希腊字母中最少受到关注的一个


# %%
def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    # 中文说明
    # 计算 Black-Scholes 模型的 Rho（按利率每变动 1 个单位计）。
    # 除以 100 可得利率每变动 1%（一个百分点）对应的 Rho。
    """
    Compute Black-Scholes rho (per 1 point change in rate).
    Divide by 100 for rho per 1% change.
    """
    if T <= 0:
        return 0.0

    d_2 = d2(S, K, T, r, sigma)

    if option_type.lower() == "call":
        return K * T * np.exp(-r * T) * stats.norm.cdf(d_2)
    else:
        return -K * T * np.exp(-r * T) * stats.norm.cdf(-d_2)


# %% [markdown]
# <a id="all-greeks-summary-function"></a>
#
# ### 汇总全部希腊字母的函数


# %%
def compute_all_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> dict:
    # 中文说明
    # 计算一个期权的全部希腊字母。
    """Compute all Greeks for an option."""
    return {
        "delta": delta(S, K, T, r, sigma, option_type),
        "gamma": gamma(S, K, T, r, sigma),
        "vega": vega(S, K, T, r, sigma) / 100,  # 按波动率每变动 1%（一个百分点）计
        "theta": theta(S, K, T, r, sigma, option_type) / 365,  # 按日计
        "rho": rho(S, K, T, r, sigma, option_type) / 100,  # 按利率每变动 1%（一个百分点）计
    }


# 测试希腊字母的计算
test_greeks = compute_all_greeks(S=100, K=100, T=0.25, r=0.05, sigma=0.20)

# 显示文字：=== 平值看涨期权的希腊字母 (S=K=100, T=0.25年, σ=20%) ===
print("=== Greeks for ATM Call (S=K=100, T=0.25yr, σ=20%) ===")
for greek, value in test_greeks.items():
    print(f"{greek.capitalize():>6}: {value:>10.6f}")

# %% [markdown]
# <a id="4-greeks-visualization"></a>
#
# ## 4. 希腊字母可视化
#
# 对期权交易者而言，了解希腊字母如何随行权价和剩余期限变化至关重要。

# %%
# 生成绘图所需的数据
strikes = np.linspace(80, 120, 41)
S_0 = DEMO_SPOT
r_0 = 0.05
sigma_0 = 0.20
times = [0.25, 0.5, 1.0]  # 3 个月，6 个月，1 年

# 针对不同到期日，计算各行权价对应的希腊字母
greeks_data = []
for T_val in times:
    for K_val in strikes:
        greeks = compute_all_greeks(S_0, K_val, T_val, r_0, sigma_0, "call")
        greeks_data.append(
            {
                "strike": K_val,
                "moneyness": S_0 / K_val,
                "time_to_exp": f"{int(T_val * 12)}M",
                "T": T_val,
                **greeks,
            }
        )

greeks_df = pl.DataFrame(greeks_data)

# %% [markdown]
# <a id="delta-vs-moneyness"></a>
#
# ### Delta 与期权的价内外程度
#
# 看涨期权的 Delta 从 0（深度虚值）过渡到 1（深度实值），曲线在平值处最陡。剩余期限越短，过渡越陡峭。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="delta",
    color="time_to_exp",
    title="Call delta against strike",
    labels={"strike": "Strike Price ($)", "delta": "Delta", "time_to_exp": "Expiration"},
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
# 显示文字：看涨期权的 Delta 随行权价变化的曲线，竖直虚线标示现货价格。行权价从最低升至最高时，Delta 从接近一降至接近零。曲线与现货价格线相交时下降最陡，此时 Delta 约为二分之一。
show_plotly_with_alt(
    fig,
    "A curve of call delta against strike price, with a dashed vertical line at the spot. It runs from near one at the lowest strikes down to near zero at the highest, falling most steeply where it crosses the spot line at around one half.",
)

# %% [markdown]
# <a id="gamma-concentration-near-atm"></a>
#
# ### Gamma 集中在平值附近
#
# Gamma 在平值处达到峰值，并随着到期日临近而大幅上升。这正是短期平值期权难以对冲的原因。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="gamma",
    color="time_to_exp",
    title="Gamma against strike",
    labels={"strike": "Strike Price ($)", "gamma": "Gamma", "time_to_exp": "Expiration"},
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
# 显示文字：Gamma 随行权价变化的曲线，竖直虚线标示现货价格。曲线只有一个峰，在现货价格线处达到最高点，向两侧逐渐降至接近零。
show_plotly_with_alt(
    fig,
    "A curve of gamma against strike price, with a dashed vertical line at the spot. It is a single hump peaking at the spot line and falling away towards zero on both sides.",
)

# %% [markdown]
# <a id="theta-decay-acceleration"></a>
#
# ### Theta 与加速的时间衰减
#
# 越临近到期，Theta 所衡量的时间衰减就越快。期权价值在到期前的最后几周下降得更快。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="theta",
    color="time_to_exp",
    title="Daily call theta against strike, by time to expiration",
    labels={
        "strike": "Strike Price ($)",
        "theta": "Theta ($/day)",
        "time_to_exp": "Expiration",
    },
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
# 显示文字：看涨期权的每日 Theta 随行权价变化的曲线，每条对应一种剩余期限，竖直虚线标示现货价格。所有曲线都位于零以下，在现货价格线附近达到最低点，其中剩余期限最短的曲线下探最深。
show_plotly_with_alt(
    fig,
    "Curves of daily call theta against strike price, one per time to expiration, with a dashed "
    "vertical line at the spot. All lie below zero and reach their most negative value near the "
    "spot line, the shortest-dated curve dipping furthest.",
)

# %% [markdown]
# <a id="vega-term-structure"></a>
#
# ### Vega 的期限结构
#
# 剩余期限越长，期权的 Vega 越高，对波动率变化也就越敏感。原因很直观：剩余时间越长，波动率影响到期支付额的机会就越多。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="vega",
    color="time_to_exp",
    title="Vega against strike, by time to expiration",
    labels={
        "strike": "Strike Price ($)",
        "vega": "Vega ($/1% vol)",
        "time_to_exp": "Expiration",
    },
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
# 显示文字：不同剩余期限下 Vega 随行权价变化的曲线，竖直虚线标示现货价格。每条曲线都呈单峰形，在现货价格线处达到峰值，剩余期限越长，峰值越高。
show_plotly_with_alt(
    fig,
    "Curves of vega against strike price for several times to expiration, with a dashed vertical line at the spot. Each is a hump peaking at the spot line, and the humps are taller for longer times to expiration.",
)

# %% [markdown]
# <a id="5-validation-against-algoseek-data"></a>
#
# ## 5. 使用 AlgoSeek 数据验证
#
# 对于同一份合约，我们将上面算出的希腊字母与供应商预先算好的值进行比较。这项比较是否有意义，取决于两个选择。两者都很容易选错，让结果看起来比实际更好。
#
# **利率必须随日期变化。** Black-Scholes 模型需要输入无风险利率，2020 年尤其不适合全年只用一个数。这十二个月里，一年期美国国债收益率下降了一个多百分点，下面的代码单元会打印年初和年末的水平。用样本期初的利率作为常数，在一月份还大致准确，但在这一年的其余时间里，误差相当于全年降幅的大半。这里改为按日期从宏观面板数据中读取利率，并实际测量使用固定利率会带来多大误差。
#
# 面板数据中最短的期限是一年，而这些期权距离到期只有二十至九十天，因此采用的是现有数据中期限最接近的利率，与期权期限并不完全匹配。这是一个实际存在的局限，这里明确指出，不加掩饰。
#
# **样本必须通过抽样取得。** 筛选后的数据框已经排好序，最前面的行都来自最早的日期。如果只读取开头几行，就只用少数几个交易日的数据验证了模型，报告结果时却仿佛覆盖了全年。下面采用随机抽样，代码单元会打印两种取样方式各自实际覆盖的交易日数。

# %%
rates = (
    load_macro()
    .select(pl.col("timestamp").cast(pl.Date).alias("date"), pl.col("dgs1"))
    .drop_nulls()
    .with_columns((pl.col("dgs1") / 100).alias("risk_free_rate"))
    .select("date", "risk_free_rate")
    .sort("date")
)
_span = rates.filter(pl.col("date").dt.year() == 2020)
# 显示文字：2020 年一年期美国国债收益率：`{_span['risk_free_rate'].min():.3%}` 至 `{_span['risk_free_rate'].max():.3%}`
print(
    f"One-year Treasury yield in 2020: {_span['risk_free_rate'].min():.3%} to "
    f"{_span['risk_free_rate'].max():.3%}"
)
# 显示文字：前五个交易日的均值为 `{_span.head(5)['risk_free_rate'].mean():.3%}`，后五个交易日的均值为 `{_span.tail(5)['risk_free_rate'].mean():.3%}`
print(
    f"  first five trading days {_span.head(5)['risk_free_rate'].mean():.3%}, "
    f"last five {_span.tail(5)['risk_free_rate'].mean():.3%}"
)

# %%
options = load_sp500_options_eda(
    symbols=["AAPL"],
    start_date="2020-01-01",
    end_date="2020-12-31",
)

# 显示文字：已载入 `{len(options):,}` 条期权记录
print(f"Loaded {len(options):,} option records")
print(f"Columns: {options.columns}")

# %% [markdown]
# 筛选后保留的是距离到期还有一两个月、且已有隐含波动率解的合约。对于这一总体，供应商提供的希腊字母才有意义。

# %%
options_filtered = (
    options.filter(
        (pl.col("days_to_maturity").is_between(20, 90))
        & (pl.col("implied_vol").is_not_null())
        & (pl.col("implied_vol") > 0.05)
        & (pl.col("implied_vol") < 2.0)
        & (pl.col("delta").is_not_null())
    )
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("date"))
    .join(rates, on="date", how="left")
    .with_columns(pl.col("risk_free_rate").forward_fill())
)

# 显示文字：筛选后剩余 `{len(options_filtered):,}` 个期权
print(f"Filtered to {len(options_filtered):,} options")
# 显示文字：覆盖 `{options_filtered['date'].n_unique()}` 个交易日和 `{options_filtered['expiration'].n_unique()}` 个到期日
print(
    f"  covering {options_filtered['date'].n_unique()} trading days and "
    f"{options_filtered['expiration'].n_unique()} expirations"
)

_head = options_filtered.head(N_GREEKS_VALIDATE)
# 显示文字：前 `{N_GREEKS_VALIDATE:,}` 行覆盖 `{_head['date'].n_unique()}` 个交易日，从 `{_head['date'].min()}` 至 `{_head['date'].max()}`
print(
    f"The first {N_GREEKS_VALIDATE:,} rows cover {_head['date'].n_unique()} trading day(s): "
    f"{_head['date'].min()} to {_head['date'].max()}"
)

greeks_sample = options_filtered.sample(N_GREEKS_VALIDATE, seed=SAMPLE_SEED)
# 显示文字：同样大小的随机样本覆盖 `{greeks_sample['date'].n_unique()}` 个交易日
print(f"A random sample of the same size covers {greeks_sample['date'].n_unique()} trading days")
options_filtered.head(5)

# %%
# 自行计算每个期权的希腊字母
validation_results = []

for row in greeks_sample.iter_rows(named=True):
    S = row["underlying_price"]
    K = row["strike"]
    T = row["years_to_maturity"]
    sigma = row["implied_vol"]
    r = row["risk_free_rate"]
    opt_type = "call" if row["call_put"] == "C" else "put"

    our_delta = delta(S, K, T, r, sigma, opt_type)
    our_gamma = gamma(S, K, T, r, sigma)
    our_vega = vega(S, K, T, r, sigma) / 100
    our_theta = theta(S, K, T, r, sigma, opt_type) / 365
    flat_delta = delta(S, K, T, FLAT_RATE_FOR_COMPARISON, sigma, opt_type)

    # AlgoSeek 提供的数值
    algoseek_delta = row["delta"]
    algoseek_gamma = row["gamma"]
    algoseek_vega = row["vega"]
    algoseek_theta = row["theta"]

    validation_results.append(
        {
            "symbol": row["symbol"],
            "date": row["date"],
            "strike": K,
            "spot": S,
            "moneyness": K / S,
            "days_to_exp": row["days_to_maturity"],
            "option_type": opt_type,
            "iv": sigma,
            "flat_delta": flat_delta,
            "our_delta": our_delta,
            "algoseek_delta": algoseek_delta,
            "our_gamma": our_gamma,
            "algoseek_gamma": algoseek_gamma,
            "our_vega": our_vega,
            "algoseek_vega": algoseek_vega,
            "our_theta": our_theta,
            "algoseek_theta": algoseek_theta,
        }
    )

validation_df = pl.DataFrame(validation_results)

# %%
# 计算验证误差
validation_df = validation_df.with_columns(
    delta_error=(pl.col("our_delta") - pl.col("algoseek_delta")).abs(),
    gamma_error=(pl.col("our_gamma") - pl.col("algoseek_gamma")).abs(),
    vega_error=(pl.col("our_vega") - pl.col("algoseek_vega")).abs(),
    theta_error=(pl.col("our_theta") - pl.col("algoseek_theta")).abs(),
)

# 汇总统计量
# 显示文字：=== 希腊字母验证结果汇总 ===
print("=== Greeks Validation Summary ===")
# 显示文字：已验证的期权数量：`{len(validation_df)}`
print(f"Options validated: {len(validation_df)}")
print()

for greek in ["delta", "gamma", "vega", "theta"]:
    error_col = f"{greek}_error"
    stats_row = validation_df.select(
        pl.col(error_col).mean().alias("mean"),
        pl.col(error_col).median().alias("median"),
        pl.col(error_col).max().alias("max"),
    )
    print(f"{greek.capitalize()}:")
    # 显示文字：平均误差：`{stats_row['mean'][0]:.6f}`
    print(f"  Mean error: {stats_row['mean'][0]:.6f}")
    # 显示文字：误差中位数：`{stats_row['median'][0]:.6f}`
    print(f"  Median error: {stats_row['median'][0]:.6f}")
    # 显示文字：最大误差：`{stats_row['max'][0]:.6f}`
    print(f"  Max error: {stats_row['max'][0]:.6f}")
    print()

# %% [markdown]
# <a id="validation-scatter-plots"></a>
#
# ### 验证结果散点图

# %% [markdown]
# 四幅子图都在同一个代码单元中绘制。如果分成多个单元绘图，papermill 会在渲染过程中刷新内嵌绘图后端，将 Delta 和 Gamma 两幅子图单独保存成一张图，导致发布的图中 Vega 和 Theta 两幅子图为空。

# %%
fig = make_subplots(rows=2, cols=2, subplot_titles=["Delta", "Gamma", "Vega", "Theta"])


# 辅助函数：在同一幅子图中绘制散点和 45° 参考线。
def _add_validation_panel(row: int, col: int, x_col: str, y_col: str, name: str) -> None:
    x_vals = validation_df[x_col].to_list()
    y_vals = validation_df[y_col].to_list()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers",
            marker=dict(size=4, opacity=0.5),
            name=name,
        ),
        row=row,
        col=col,
    )
    lo = min(min(x_vals), min(y_vals))
    hi = max(max(x_vals), max(y_vals))
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(dash="dash", color=COLORS["negative"]),
            showlegend=False,
        ),
        row=row,
        col=col,
    )


_add_validation_panel(1, 1, "algoseek_delta", "our_delta", "Delta")
_add_validation_panel(1, 2, "algoseek_gamma", "our_gamma", "Gamma")
_add_validation_panel(2, 1, "algoseek_vega", "our_vega", "Vega")
_add_validation_panel(2, 2, "algoseek_theta", "our_theta", "Theta")

# 显示文字：自行计算的希腊字母值与供应商数值的对比，图中以 $y=x$ 为参考线
fig.update_layout(
    height=600,
    title_text="Our Greeks against the vendor's, with the identity line",
    showlegend=False,
)
fig.update_xaxes(title_text="AlgoSeek", row=2, col=1)
fig.update_xaxes(title_text="AlgoSeek", row=2, col=2)
# 显示文字：自行计算值
fig.update_yaxes(title_text="Our Calculation", row=1, col=1)
fig.update_yaxes(title_text="Our Calculation", row=2, col=1)

# 显示文字：四幅散点图分别对比 Delta、Gamma、Vega 和 Theta 的自行计算值与供应商数值，每幅图中的虚线表示两者相等。各图中的散点都紧贴虚线，几乎将其遮住。
show_plotly_with_alt(
    fig,
    "Four scatter panels, one each for delta, gamma, vega and theta, plotting our computed value against the vendor's with a dashed identity line through each. In every panel the points lie along that line closely enough to obscure it.",
)

# %% [markdown]
# <a id="sources-of-discrepancy"></a>
#
# ### 差异的来源
#
# 对于同一份合约，两种 Black-Scholes 实现的结果可能因多种因素而有差异，包括利率、股息、行权方式、求根算法，以及双方记录标的价格的时刻。列出这些因素很容易，却无法据此确定原因。其中两个因素可以给出可用这份数据检验的预测。
#
# **利率。** 如果固定利率确实有影响，改用各日期对应的利率就应当能缩小残差。我们对样本中的每个期权都按两种利率做了计算，因此可以直接比较结果，无须停留在推测上。

# %%
_flat_err = (validation_df["flat_delta"] - validation_df["algoseek_delta"]).abs()
_dated_err = validation_df["delta_error"]
# 显示文字：采用 `{FLAT_RATE_FOR_COMPARISON:.1%}` 固定利率时的 Delta 残差：均值 `{_flat_err.mean():.5f}`，最大值 `{_flat_err.max():.4f}`
print(
    f"Delta residual with a flat {FLAT_RATE_FOR_COMPARISON:.1%} rate: "
    f"mean {_flat_err.mean():.5f}, max {_flat_err.max():.4f}"
)
# 显示文字：采用各日期对应利率时的 Delta 残差：      均值 `{_dated_err.mean():.5f}`，最大值 `{_dated_err.max():.4f}`
print(
    f"Delta residual with the per-date rate:      "
    f"mean {_dated_err.mean():.5f}, max {_dated_err.max():.4f}"
)
# 显示文字：均值降幅：`{1 - _dated_err.mean() / _flat_err.mean():.0%}`
print(f"Reduction in the mean: {1 - _dated_err.mean() / _flat_err.mean():.0%}")

# %% [markdown]
# 利率解释了很大一部分差异，使用固定利率明显放大了残差。这一点值得仔细看，因为固定利率原本很可能看起来没有问题：如果只用文件开头几行验证，由于这些行全都来自一月初，为一月初选定的利率当然几乎完全正确。两种取巧做法相互掩盖，这类错误往往就这样一直留了下来。
#
# **行权方式。** `option_style` 列表明，文件中的每份合约都是美式期权，而这里用的是欧式期权公式。对于深度实值看跌期权，提前行权的价值最大，因为持有人可以立即按行权价卖出并收到款项，无须等到到期。因此，如果行权方式是残差的主要来源，深度实值看跌期权对应的记录就应当有最大的残差。

# %%
# 显示文字：文件中 option_style 的取值：`{options['option_style'].unique().to_list()}`
print(f"option_style values in the file: {options['option_style'].unique().to_list()}")
_by_side = (
    validation_df.with_columns(
        pl.when(pl.col("moneyness") < 0.9)
        .then(pl.lit("K below 0.9 S"))
        .when(pl.col("moneyness") <= 1.1)
        .then(pl.lit("near the money"))
        .otherwise(pl.lit("K above 1.1 S"))
        .alias("bucket")
    )
    .group_by("option_type", "bucket")
    .agg(pl.col("delta_error").mean().alias("mean_error"), pl.len().alias("n"))
    .sort("option_type", "bucket")
)
_by_side

# %% [markdown]
# 数据并未印证这一预测：不论看涨还是看跌期权，残差都在**接近平值时**最大，而深度实值看跌期权的残差在六组中最小。
#
# **这个结果不足以排除行权方式的影响，原因需要说清楚。** 提前行权的影响首先体现在期权的*价格*上。对于深度实值看跌期权，这一因素对 Delta 的影响较弱，因为在这样的实值程度下，美式和欧式看跌期权的 Delta 都牢牢贴近负一。这项检验偏偏在 Delta 最难体现行权方式影响的地方寻找这种影响，因此这里的残差很小说明不了多少问题。表格确实揭示了残差集中在哪里，无论成因如何，这都是数据呈现的事实。
#
# 残差最大的地方在平值附近，那里也是 Gamma 最高的地方，而标的价格的输入差异正是通过 Gamma 转化为 Delta 差异的。因此，输入差异可能是原因之一。由此也可以把残差换算成读者容易判断的量：将残差除以 Gamma，即可得到产生同样 Delta 差异所需的标的价格变动。

# %%
_implied = validation_df.filter(pl.col("our_gamma") > 0).with_columns(
    (pl.col("delta_error") / pl.col("our_gamma")).alias("implied_spot_gap")
)
# 显示文字：Delta 残差与 Gamma 的相关系数：`{validation_df.select(pl.corr('delta_error', 'our_gamma'))[0, 0]:.2f}`
print(
    f"Correlation of the delta residual with gamma: "
    f"{validation_df.select(pl.corr('delta_error', 'our_gamma'))[0, 0]:.2f}"
)
# 显示文字：足以解释残差的现货价差：中位数为 $`{_implied['implied_spot_gap'].median():.2f}`，标的价格中位数为 $`{_implied['spot'].median():.2f}`
print(
    f"Spot difference that would explain the residual: median "
    f"${_implied['implied_spot_gap'].median():.2f} on a median underlying of "
    f"${_implied['spot'].median():.2f}"
)
# 显示文字：占标的价格的比例：`{(_implied['implied_spot_gap'] / _implied['spot']).median():.2%}`
print(
    f"  as a fraction of the underlying: "
    f"{(_implied['implied_spot_gap'] / _implied['spot']).median():.2%}"
)

# %% [markdown]
# 现货价差只需达到标的价格的百分之零点几，就足以解释剩余残差。这只是换一种方式表示残差，并未确定其成因：这样大小的现货价差与观察结果*相符*，其他若干因素也同样相符，包括前一项检验未能排除的行权方式。这个数值让我们可以直观判断残差的大小，按这个尺度衡量，残差很小。
#
# 到这里，我们已经量化并确认了一项残差来源，也估出了剩余残差的大小，但尚未解释其成因。利率是我们自己选择的，而我们确实选错了。纠正之后，很大一部分差异便得到了解释。要为剩余差异归因，需要做控制比较：每次只改变一个因素，保持其余条件，包括定价模型和各项输入不变。这份文件没有记录供应商使用的模型和输入，无法支持这种比较。如实交代这一点，分析就可以收尾了。这比列出五个可能的原因、让人以为列举就等于检验更妥当。

# %% [markdown]
# <a id="6-computing-iv-from-market-prices"></a>
#
# ## 6. 根据市场价格计算隐含波动率
#
# 下面演示如何根据观察到的期权价格计算隐含波动率，并将结果与数据中提供的隐含波动率进行比较。

# %% [markdown]
# 要让比较有意义，还必须增加一个筛选条件。`options_filtered` 保留了所有具有可用隐含波动率的记录，而笔记本 07 已经表明，这份文件中只有约七成波动率是从报价直接求出的。其余数值来自外推、插值，或取自配对的看涨和看跌期权中的另一方。把我们的求解结果与供应商未经求解而填入的数值比较，衡量的是供应商的回退规则，无法评价任何一方的求解器。

# %%
iv_candidates = options_filtered.filter(pl.col("iv_convergence") == "Converged")
# 显示文字：供应商从报价求得波动率的记录数：`{len(iv_candidates):,}` 行，共 `{len(options_filtered):,}` 行
print(
    f"Rows with a vendor volatility solved from the quote: {len(iv_candidates):,} of "
    f"{len(options_filtered):,}"
)
iv_sample = iv_candidates.sample(N_IV_VALIDATE, seed=SAMPLE_SEED)
iv_validation = []

for row in iv_sample.iter_rows(named=True):
    S = row["underlying_price"]
    K = row["strike"]
    T = row["years_to_maturity"]
    market_price = row["mid_price"]
    opt_type = "call" if row["call_put"] == "C" else "put"

    intrinsic = max(0.0, S - K) if opt_type == "call" else max(0.0, K - S)

    if market_price is not None and market_price > 0:
        computed_iv = implied_volatility(market_price, S, K, T, row["risk_free_rate"], opt_type)

        iv_validation.append(
            {
                "symbol": row["symbol"],
                "strike": K,
                "days_to_exp": row["days_to_maturity"],
                "option_type": opt_type,
                "market_price": market_price,
                "time_value": market_price - intrinsic,
                "computed_iv": computed_iv,
                "algoseek_iv": row["implied_vol"],
            }
        )

iv_df = pl.DataFrame(iv_validation)
iv_solved = iv_df.drop_nulls("computed_iv")
# 显示文字：尝试求解的期权数量：`{len(iv_df)}`
print(f"Options attempted: {len(iv_df)}")
# 显示文字：求解器返回波动率的数量：`{len(iv_solved)}`
print(f"  solver returned a volatility: {len(iv_solved)}")
# 显示文字：求解失败的数量：                `{len(iv_df) - len(iv_solved)}`
print(f"  solver failed:                {len(iv_df) - len(iv_solved)}")

# %% [markdown]
# 这里统计求解失败的次数，不直接丢弃失败记录。如果求解器悄悄丢弃无法处理的情形，只对其余记录取平均值，那么它报告的只是易求解子集的准确度。

# %%
iv_df = iv_solved.with_columns(
    iv_diff=(pl.col("computed_iv") - pl.col("algoseek_iv")).abs(),
)

# 显示文字：`{len(iv_df)}` 个期权的隐含波动率与供应商数值之差的绝对值：
print(f"Absolute difference from the vendor's implied volatility, over {len(iv_df)} options:")
# 显示文字：中位数 `{iv_df['iv_diff'].median():.4f}`
print(f"  median {iv_df['iv_diff'].median():.4f}")
# 显示文字：均值   `{iv_df['iv_diff'].mean():.4f}`
print(f"  mean   {iv_df['iv_diff'].mean():.4f}")
print(f"  90th percentile {iv_df['iv_diff'].quantile(0.9):.4f}")
# 显示文字：与供应商数值相差小于 0.01 的期权：`{iv_df.filter(pl.col('iv_diff') < 0.01).height}` 个，共 `{len(iv_df)}` 个
print(
    f"  within 0.01 of the vendor: {iv_df.filter(pl.col('iv_diff') < 0.01).height} of {len(iv_df)}"
)

# %% [markdown]
# 每个期权都成功求得了解，两方结果也很接近：差异的中位数是五分之一个波动率百分点，大部分记录与供应商数值的差异都在一个百分点以内。
#
# 这一点值得细看，因为去掉 `iv_convergence` 筛选条件再做同样的比较，结果就大不相同：有些期权求解失败，差异的均值是中位数的许多倍。这些现象都不是求解器造成的。比较时纳入了供应商通过外推而非求解得到的波动率，却把由此产生的差异当作两种实现执行同一计算时的分歧。
#
# 下表按时间价值对筛选后剩余的记录分组，没有发现类似的组间差异。

# %%
iv_by_time_value = (
    iv_df.with_columns(
        pl.when(pl.col("time_value") < 0.05)
        .then(pl.lit("under 5 cents"))
        .when(pl.col("time_value") < 1.0)
        .then(pl.lit("5 cents to a dollar"))
        .otherwise(pl.lit("over a dollar"))
        .alias("time_value_bucket")
    )
    .group_by("time_value_bucket")
    .agg(
        pl.len().alias("n"),
        pl.col("iv_diff").median().alias("median_diff"),
        pl.col("iv_diff").max().alias("max_diff"),
    )
    .sort("median_diff")
)
iv_by_time_value

# %% [markdown]
# 各组的结果相近，但有一组没有出现：在供应商直接求解的记录中，时间价值低于五美分的期权几乎不存在。
#
# 这组记录的缺席本身就是发现，也为未经筛选的比较为何表现如此之差提供了线索。隐含波动率由期权价格反推得到，而 Vega 衡量价格对波动率的敏感度。当 Vega 接近零时，小到无法体现在报价中的价格变动，就能让反推出的隐含波动率大幅变化。问题不在于求解器：给定相同的价格，两个收敛的求解器会找到同一个根。问题在于价格的精度：报价只能精确到最小报价单位，而当 Vega 很小时，一个最小报价单位就对应很宽的波动率区间。
#
# 下一个代码单元直接测量这个区间的宽度。对每个期权，分别将中间价上调和下调半个最小报价单位，再各求解一次。两个结果之差，就是仅凭报价无法确定的波动率范围。这里从未经收敛条件筛选的数据框中抽样，因为我们研究的正是时间价值很低的期权，而按供应商的条件筛选会把它们剔除。

# %%
TICK = 0.01


def with_time_value(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 添加时间价值，即期权价格扣除内在价值后的部分。
    """Add the part of the price that is not intrinsic value."""
    intrinsic = (
        pl.when(pl.col("call_put") == "C")
        .then(pl.max_horizontal(pl.lit(0.0), pl.col("underlying_price") - pl.col("strike")))
        .otherwise(pl.max_horizontal(pl.lit(0.0), pl.col("strike") - pl.col("underlying_price")))
    )
    return frame.with_columns((pl.col("mid_price") - intrinsic).alias("time_value"))


def iv_interval_width(row: dict) -> float | None:
    # 中文说明
    # 价格分别上调和下调半个最小报价单位所对应的波动率区间宽度。
    """Volatility spanned by moving the price half a tick either way."""
    args = (row["strike"], row["years_to_maturity"], row["risk_free_rate"])
    opt = "call" if row["call_put"] == "C" else "put"
    lo = implied_volatility(row["mid_price"] - TICK / 2, row["underlying_price"], *args, opt)
    hi = implied_volatility(row["mid_price"] + TICK / 2, row["underlying_price"], *args, opt)
    return None if lo is None or hi is None else abs(hi - lo)


_tick_sample = with_time_value(options_filtered).sample(N_IV_VALIDATE, seed=SAMPLE_SEED)
tick_sensitivity = _tick_sample.select("mid_price", "time_value").with_columns(
    pl.Series("tick_iv_width", [iv_interval_width(r) for r in _tick_sample.iter_rows(named=True)])
)

tick_by_time_value = (
    tick_sensitivity.with_columns(
        pl.when(pl.col("time_value") < 0.05)
        .then(pl.lit("under 5 cents"))
        .when(pl.col("time_value") < 1.0)
        .then(pl.lit("5 cents to a dollar"))
        .otherwise(pl.lit("over a dollar"))
        .alias("time_value_bucket")
    )
    .group_by("time_value_bucket")
    .agg(
        pl.len().alias("attempted"),
        pl.col("tick_iv_width").is_null().sum().alias("no_solve_at_one_end"),
        pl.col("tick_iv_width").median().alias("median_iv_span_of_one_tick"),
    )
    .sort("median_iv_span_of_one_tick", nulls_last=True)
)
# 显示文字：一个最小报价单位的价格不确定性所对应的波动率区间宽度。
print("Volatility spanned by one tick of price uncertainty.")
# 显示文字：`no_solve_at_one_end` 统计至少有一个扰动后的价格无法反推出波动率的期权数量，
print("`no_solve_at_one_end` counts options where a perturbed price could not be inverted at")
# 显示文字：原因是价格低于内在价值，或根在求解器的搜索区间之外。各组中位数
print("all: below intrinsic value, or outside the solver's bracket. Each median is")
# 显示文字：仅根据两个端点都能求解的记录计算；被排除的记录没有可供求平均的区间宽度。
print("conditional on both endpoints solving; the excluded rows have no width to average.")
tick_by_time_value

# %% [markdown]
# 对时间价值很低的期权，一个最小报价单位对应的波动率区间比其他期权宽几个数量级。
# 各组中位数仅根据两个扰动价格都能反推出波动率的记录计算。只要有一个价格无法反推，
# 该记录就单独计入另一列，而这些记录集中在同一组。这些记录根本没有
# 可计算的区间宽度：价格低于内在价值时，不存在与之对应的波动率；根在求解器的搜索区间之外时，
# 求解器找不到它。因此，两种情况下都没有宽度可计入平均值，也都无法判断
# 相应宽度原本会高于还是低于所报告的中位数。
# 这里没有测算排除这些记录会使结果偏向哪个方向，因此，中位数只代表成功求解记录的区间宽度，
# 解读时要同时查看旁边的计数。
#
# 把这两列结合起来看，在时间价值很低的那一组中，仅凭报价无法把波动率确定到有实用意义的精度。
# 即使两种实现给出的结果不同，也不能说它们对同一个有确定答案的问题给出了不同答案；
# 价格本身就没有确定答案。
#
# 供应商的记录也呈现出相关规律，下面加以量化。

# %%
_by_code = (
    with_time_value(options_filtered)
    .with_columns((pl.col("iv_convergence") == "Converged").alias("solved_from_quote"))
    .group_by("solved_from_quote")
    .agg(
        pl.len().alias("rows"),
        (pl.col("time_value") < 0.05).mean().alias("share_under_5_cents"),
    )
    .sort("solved_from_quote")
)
_by_code

# %% [markdown]
# 几乎没有时间价值的期权在供应商直接求解的记录中所占的比例，比在其余记录中低许多倍。
# 这说明两种筛选条件有很强的关联，但两者并不等价：
# `07_sp500_options_eda` 中的状态码涵盖多种触发备用处理的情形，
# 包括买价接近零、价格等于内在价值、求解未收敛。
# 时间价值很低只是可能引发这些情形的原因之一。这里的结果既不能确定某条记录符合哪种情形，
# 也不能说明供应商采用相应处理的意图。
#
# 因此，这两种筛选条件不能互换，本笔记本在分析时也作了区分。
# 这里使用 `iv_convergence`，因为它是供应商对各个数值生成方式的记录。
# 我们还报告了实际测得的时间价值与求解状态之间的关联，借此说明为什么需要
# 这样的记录。
#
# 在实践中，由此得到的是筛选办法，而非修正办法。从几乎一文不值的期权价格反推的
# 隐含波动率不能当作测量值，也不应作为特征。本节按照 `iv_convergence` 进行筛选，
# 这也是 `07_sp500_options_eda` 推荐的做法。这样做就是把上述判断付诸实践，
# 也正因如此，上文在计算任何比较指标之前，就已将比较范围限定为
# 直接求解的记录。

# %%
# 散点图
# 显示文字：反推的隐含波动率与供应商数值的比较
fig = px.scatter(
    iv_df.to_pandas(),
    x="algoseek_iv",
    y="computed_iv",
    color="option_type",
    title="Recovered implied volatility against the vendor's",
    labels={
        "algoseek_iv": "AlgoSeek IV",
        "computed_iv": "Our Computed IV",
        "option_type": "Type",
    },
    opacity=0.6,
)
fig.add_trace(
    go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        name="Perfect Match",
    )
)
fig.update_layout(height=500)
# 显示文字：散点图比较了我们的求根算法反推的隐含波动率与供应商给出的数值，虚线表示两者相等。散点紧贴虚线分布。
show_plotly_with_alt(
    fig,
    "A scatter of the implied volatility recovered by our root-finder against the vendor's, with a dashed identity line. The points lie tightly along the line.",
)

# %% [markdown]
# <a id="7-practical-considerations"></a>
#
# ## 7. 实务考量
#
# <a id="when-black-scholes-breaks-down"></a>
#
# ### Black-Scholes 模型何时失效
#
# | 情形 | 问题 | 替代方法 |
# |----------|---------|---------------------|
# | 深度虚值期权 | 对数正态假设低估了尾部风险的价格 | 使用跳跃扩散模型或局部波动率模型 |
# | 临近到期的平值期权 | Gamma 急剧增大 | 使用已实现波动率代替隐含波动率 |
# | 派息股票 | 远期价格有误 | 使用考虑股息调整的模型 |
# | 美式期权 | 未计入提前行权的价值 | 使用二叉树或近似方法 |
# | 波动率聚集 | 波动率恒定的假设不成立 | 使用 GARCH 或随机波动率模型 |
#
# <a id="the-greeks-in-practice"></a>
#
# ### 希腊字母在实务中的应用
#
# **对冲：**
# - 通过买卖标的股票进行 Delta 对冲
# - 根据 Gamma 判断需要多频繁地调整对冲头寸
# - 波动率变动带来的 Vega 敞口往往占主导地位
#
# **交易：**
# - 希腊字母有助于识别相对价值
# - 高 Gamma + 低权利金 = 可能存在错误定价
# - Theta/Vega 比率可用于波动率交易
#
# **风险管理：**
# - 汇总投资组合的各项希腊字母敞口
# - 在极端情景下进行压力测试
# - 希腊字母提供局部近似，市场大幅变动时需要完整地重新定价

# %% [markdown]
# <a id="8-key-takeaways"></a>
#
# ## 8. 要点回顾
#
# 1. **在可以自检的地方，代码实现达到了数值精度。** 看跌–看涨平价关系在数值精度范围内成立，
#    Brent 求解器也能以同一数量级的精度反推出原先给定的波动率。
#    这些检查能确认代码正确实现了公式，却完全不能说明这些公式是否适用于
#    这里的合约。
#
# 2. **2020 年不宜使用固定的无风险利率，本笔记本量化了这样做的代价。**
#    一年期美国国债收益率在这一年里下降了一个多百分点，验证部分已输出其变动范围，
#    此处不再重复。按日期读取利率，取代固定利率，
#    显著缩小了我们计算的 Delta 与供应商数值之间的残差。
#    具体降幅已在上文输出，此处不再列出。
#
# 3. **两种简化做法掩盖了彼此的问题。** 利率按一月初的水平选取，
#    验证时读取的是文件开头的记录，而这些记录全部来自一月 2 日。
#    如果只在固定利率恰好适用的那一天验证，它看起来就像是个选得很好的常数。
#    现在从全年随机抽样，笔记本还会输出文件开头的记录实际覆盖了多少个交易日，
#    让读者可以亲眼看出问题
#    出在哪里。
#
# 4. **检验未发现预期的行权方式效应，但不能据此排除其影响。** 这里的合约全部是美式期权，
#    而公式针对欧式期权。提前行权对深度实值看跌期权最有价值，
#    因此预计这些记录的残差最大，实际却最小。然而，提前行权影响的是期权价格，
#    而它对 Delta 的影响恰恰在这里最弱，因为深度实值时，美式和欧式看跌期权的 Delta 都紧贴下界。
#    如果专门在效应最难观察到的地方检验，那么无论支持还是反对这一解释，证据都很弱。
#    本笔记本明确指出了这一点，没有把检验结果当作定论。
#
# 5. **剩余残差的大小可以界定，成因仍未确定。** 残差集中在 Gamma 最高的地方，
#    即 Delta 对输入最敏感的地方。将残差除以 Gamma，就能把它换算成会产生同等 Delta 差距的
#    标的现货价格差，仅相当于标的价格的百分之零点几。
#    这样换算便于判断分歧有多大，也表明分歧很小，但不能据此确定原因。
#    要查明原因，需要在比较时控制模型和每项输入，而文件并未记录供应商采用的模型和输入。
#
# 6. **验证是否可信，取决于选来比较的总体是否合适。** 隐含波动率检查最初纳入了所有波动率可用的记录，
#    其中约三分之一的波动率是供应商外推得到的，并非根据报价求解。
#    这样比较时，部分记录求解失败，误差均值是中位数的许多倍。这些现象都源于
#    将求解结果与未经求解的数值作比较。先按 `iv_convergence` 筛选后，
#    剩余每条记录的两组数值都很接近。
#
# 7. **时间价值很低与供应商采用备用处理的状态码密切相关，
#    但两者是不同的筛选条件。** 几乎没有时间价值的期权在直接求解的记录中所占的比例，比在其余记录中低两个数量级。
#    对这些期权，一个最小报价单位的价格不确定性所对应的波动率区间宽数十倍。
#    两者关联很强，机制也很清楚，但这些状态码涵盖多种不同情形，
#    这里的结果无法判断某条记录具体符合哪一种。应使用 `iv_convergence`，
#    因为它记录了供应商实际采用的处理方式，不能用时间价值阈值代替。
#
# 8. **希腊字母衡量的是局部敏感度。** 图中可以看到，随着到期日临近，平值附近的 Delta 曲线变陡，
#    Gamma 在此达到峰值。这也是 Black-Scholes 模型的假设
#    最难成立的情形。
#
#
# <a id="next-steps"></a>
#
# ## 后续学习
#
# - 第 8 章：用期权数据构建特征（隐含波动率信号、波动率偏斜指标）。
# - 第 9 章：评估基于隐含波动率的信号对股票的预测能力。
# - 第 12 章及以后（12+）：使用期权衍生特征的机器学习模型。
# - 第 16 章：策略回测，包括 `sp500_options` 卖出跨式策略案例
#   和 `sp500_equity_option_analytics` 隐含波动率特征案例。
