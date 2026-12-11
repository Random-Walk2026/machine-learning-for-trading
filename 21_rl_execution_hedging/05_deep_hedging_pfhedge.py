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
# <a id="deep-hedging-under-transaction-costs"></a>
#
# # 考虑交易成本的深度对冲
#
# **第 21 章：用强化学习执行交易与对冲风险**
#
# <a id="purpose"></a>
#
# ## 目的
#
# Black–Scholes 理论指出，持有 $\Delta = \Phi(d_1)$ 单位的标的资产并连续调仓，便可以精确复制一份看涨期权，为空头对冲。问题恰好出在两个词上。*连续*调仓不可行，对冲只能在离散时点调整，两次调整之间持仓就可能偏离所需数量。*精确*复制假设调仓免费，而每次调整实际上都要跨越买卖价差。这两项摩擦同时存在时，完美复制不再可能，问题也从如何复制变成可以接受什么形状的损益分布。
#
# 深度对冲直接面对这一问题。它先为终端损益选定一个风险度量，然后在确实存在的摩擦下训练网络，使该指标最小，而无需先从复制推导出头寸，再为无法满足的无摩擦条件作补充解释。本笔记本训练一个这样的对冲策略，并将其与解析 Delta 对冲、考虑摩擦的解析规则、从零实现的同一深度对冲思路及表格型价值学习基准比较。所有方法使用完全相同的价格路径和同一种损益口径。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 写出存在比例交易成本时，已对冲空头期权的自融资损益公式，并将库的实现与自己的实现对照核查。
# - 使用 `pfhedge` 训练以预期损失（expected shortfall，ES）为目标的对冲策略，解释优化尾部指标与优化方差会让对冲有何不同。
# - 在 PyTorch 中从零实现同样的方法，包括逐步推演、可微损益与尾部损失，再在同样的路径上与库实现对照。
# - 在查看评估集之前，先在验证集上选择训练种子，并解释若顺序颠倒，选择过程会给评估带来什么代价。
# - 依据损益分布的形状比较不同对冲策略，用保留尾部细节的经验累积分布函数，呈现均值或直方图可能掩盖的差异。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 21.6 节，*应用三：衍生品深度对冲*。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - 第 19 章风险度量，包括在险价值和预期损失。
# - `pfhedge`，项目的主要依赖之一。
# - 若要复现仓库中保存的数值，需要 CUDA 设备。即使设置了种子，PyTorch 训练也依赖设备；更换设备或 CUDA、PyTorch 构建版本，应预期损益结果会不同。设置单元会输出保存结果那次运行使用的版本。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 考虑交易成本的深度对冲：比较学到的对冲策略、解析基准与表格型基准。
"""Deep hedging under transaction costs - a learned hedge against analytical and tabular baselines."""

import platform
import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# 在 Python 3.14 下导入 pfhedge 时，其文档字符串会触发 SyntaxWarning，与本次运行无关。收敛、溢出和无效值警告仍会显示，因为它们指出可能影响对冲结果的情况。
warnings.filterwarnings("ignore", category=SyntaxWarning, module="pfhedge")

import pfhedge
from pfhedge.instruments import EuropeanOption, HestonStock
from pfhedge.nn import (
    BlackScholes,
    ExpectedShortfall,
    Hedger,
    MultiLayerPerceptron,
    WhalleyWilmott,
)

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 显示文字：Python 版本 `{platform.python_version()}` | pfhedge 版本 `{pfhedge.__version__}` | torch 版本 `{torch.__version__}`
print(
    f"python {platform.python_version()} | pfhedge {pfhedge.__version__} | "
    f"torch {torch.__version__}"
)
# 显示文字：CUDA 构建版本 `{torch.version.cuda}` | 设备
print(
    f"cuda build {torch.version.cuda} | device "
    + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
)

# %% tags=["parameters"]
N_PATHS = 10_000  # 训练、验证和评估集各自的路径数
N_STEPS = 20  # 期权起始日至到期日之间可调仓的次数
MATURITY = 30 / 365  # 期权存续时间，以年计
SPOT = 100.0  # 标的初始价格，仅用于将损益换算为货币金额呈现
STRIKE = 100.0  # 被对冲看涨期权的执行价，期初为平值
COST_BPS = 10  # 比例交易成本，按交易名义金额的基点数计
N_EPOCHS = 200  # 优化器遍历训练路径的轮数
EXPECTED_SHORTFALL_Q = 0.05  # 训练目标计算尾部平均时所用的尾部概率
HESTON_V0_VOL = 0.20  # Heston 过程的初始波动率和长期波动率
HESTON_KAPPA = 1.5  # 方差回归长期水平的速度
HESTON_SIGMA = 0.35  # 方差过程本身的波动率
HESTON_RHO = -0.7  # 价格冲击与方差冲击之间的相关系数
WHALLEY_WILMOTT_RISK_AVERSION = 1.0  # 决定不交易区间宽度的风险厌恶参数
TRAINING_SEEDS = [42, 314, 2718]  # 每个种子训练一次
VALIDATION_SEED = 777  # 用于选择训练种子的路径
EVAL_SEED = 999  # 用于计算全部报告结果的路径
QLBS_TRAIN_SEED = 10_999  # 供表格型基准训练的路径
SEED = 42

# %%
set_global_seeds(SEED)

# pfhedge 内部均以初始现货价格为单位，因此执行价使用相同口径，最后再将损益换算回货币金额。
COST_RATE = COST_BPS / 10_000
PFHEDGE_STRIKE = STRIKE / SPOT
DT = MATURITY / N_STEPS

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 这些设置决定什么
#
# `N_STEPS` 和 `COST_BPS` 共同构成这个问题。如果能够连续且免费地调仓，Delta 对冲就可以精确复制，无需再学习。一个月只有二十个调仓日，对冲数量在相邻两日之间可能不再合适；每次调整又要支付十个基点，过于频繁地纠偏，成本可能高于误差本身。下文的各个方法对这种取舍应落在何处给出不同答案。

# %%
display(
    Markdown(f"""
- **Instrument**: a European call struck at {STRIKE:,.0f} on an underlying starting at
  {SPOT:,.0f}, expiring in {MATURITY * 365:.0f} days. The notebook is short the option and
  hedges it.
- **Rebalancing**: {N_STEPS} dates, so one adjustment every
  {MATURITY * 365 / N_STEPS:.1f} days.
- **Transaction cost**: {COST_BPS} basis points of the notional traded, charged on every
  adjustment in both directions.
- **Objective**: expected shortfall at {EXPECTED_SHORTFALL_Q:.0%}, the average P&L over the
  worst {EXPECTED_SHORTFALL_Q:.0%} of paths.
- **Paths**: {N_PATHS:,} in each of three independent sets - one to train on, one to select
  the training seed on, one to report every number from.
""")
)

# %% [markdown]
# <a id="1-the-problem-stated-as-a-pl"></a>
#
# ## 1. 用损益表述问题
#
# 本笔记本卖空一份看涨期权，在每个区间内持有 $\delta_t$ 单位的标的。期初之后不额外注资或提款，因此对冲组合的到期损益为
#
# $$\text{P\&L} = \underbrace{\sum_{t} \delta_t (S_{t+1} - S_t)}_{\text{hedge gains}}
#   \; - \; \underbrace{c \sum_{t} |\delta_t - \delta_{t-1}| \, S_t}_{\text{transaction costs}}
#   \; - \; \underbrace{\max(S_T - K, 0)}_{\text{option payoff}}$$
#
# 其中 $c$ 是比例成本率，$\delta_{-1} = 0$。这称为**自融资**：对冲所需资金来自自身的盈亏，对外发生的唯一现金流是到期应支付的期权收益。
#
# 完美对冲会使这个量恒定。在离散调仓和交易成本下，它成为一个分布，整个问题就是更愿意接受哪个分布。
#
# <a id="the-objective-expected-shortfall"></a>
#
# ### 目标：预期损失
#
# 概率水平 $q$ 的**预期损失**又称条件在险价值，取表现最差的 $q$ 比例路径的平均损益，并取相反数表作损失：
#
# $$\mathrm{ES}_q = -\,\mathbb{E}\!\left[\,\text{P\&L} \mid \text{P\&L} \le F^{-1}(q)\,\right]$$
#
# 最小化它与最小化方差不同。方差对意外获利和意外亏损同样惩罚；预期损失只关注亏损一侧的尾部。若两个对冲策略在最差百分之五的结果上相同，无论其余分布有何不同，这个指标都无从区分。

# %% [markdown]
# <a id="2-the-market-a-stochastic-volatility-underlying"></a>
#
# ## 2. 市场：具有随机波动率的标的资产
#
# 标的遵循 **Heston** 过程：价格波动率本身是随机的，会均值回归，并与价格负相关。
#
# $$dS_t = \sqrt{v_t}\,S_t \, dW^S_t, \qquad
# dv_t = \kappa(\theta - v_t)\,dt + \sigma \sqrt{v_t}\, dW^v_t, \qquad
# d\langle W^S, W^v\rangle_t = \rho \, dt$$
#
# 这一选择影响比较的含义。Black–Scholes Delta 假设波动率恒定，因此用在 Heston 路径上时，既有离散化误差，也使用了与生成过程不相符的模型。这部分差距是学习策略可能补足的，也是本例让解析基准读取每条路径上实际波动率而非共用一个常数的原因。否则，它们落后可能只是因为少了一项信息，而非对摩擦的处理有所不同。


# %%
def build_option(seed: int, n_paths: int) -> EuropeanOption:
    # 中文说明
    # 模拟一组独立的 Heston 路径及基于这些路径的看涨期权。
    """Simulate one independent set of Heston paths and the call written on them."""
    torch.manual_seed(seed)
    stock = HestonStock(
        kappa=HESTON_KAPPA,
        theta=HESTON_V0_VOL**2,
        sigma=HESTON_SIGMA,
        rho=HESTON_RHO,
        cost=COST_RATE,
        dt=DT,
        device=DEVICE,
    )
    option = EuropeanOption(stock, maturity=MATURITY, strike=PFHEDGE_STRIKE).to(device=DEVICE)
    option.simulate(n_paths=n_paths)
    return option


train_options = {seed: build_option(seed, N_PATHS) for seed in TRAINING_SEEDS}
validation_option = build_option(VALIDATION_SEED, N_PATHS)
eval_option = build_option(EVAL_SEED, N_PATHS)

# %% [markdown]
# <a id="what-the-paths-look-like"></a>
#
# ### 路径是什么样的？
#
# 左图显示价格最后相对于执行价的位置，这决定了期权到期时的实值程度。右图展示存续期内的波动率：它从长期水平出发，随后向外散开。能读取波动率的对冲策略可以对此作出反应。

# %%
eval_spot = eval_option.ul().spot.detach().cpu().numpy()
eval_vol = eval_option.ul().volatility.detach().cpu().numpy()
time_days = np.arange(eval_spot.shape[1]) * DT * 365

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Price paths, in units of the initial spot", "Realised volatility"),
    horizontal_spacing=0.12,
)
for path in range(60):
    fig.add_trace(
        go.Scatter(
            x=time_days,
            y=eval_spot[path],
            line=dict(color=COLORS["blue"], width=0.7),
            opacity=0.35,
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_days,
            y=eval_vol[path],
            line=dict(color=COLORS["copper"], width=0.7),
            opacity=0.35,
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
fig.add_hline(
    y=PFHEDGE_STRIKE,
    line=dict(color=COLORS["neutral"], width=1.5, dash="dash"),
    annotation_text="strike",
    row=1,
    col=1,
)
fig.add_hline(
    y=HESTON_V0_VOL,
    line=dict(color=COLORS["neutral"], width=1.5, dash="dash"),
    annotation_text="long-run level",
    row=1,
    col=2,
)
# 显示文字：价格／初始现货价
fig.update_yaxes(title_text="Price / initial spot", row=1, col=1)
# 显示文字：波动率
fig.update_yaxes(title_text="Volatility", row=1, col=2)
# 显示文字：距到期日的天数
fig.update_xaxes(title_text="Days to expiry", autorange="reversed", row=1, col=1)
fig.update_xaxes(title_text="Days to expiry", autorange="reversed", row=1, col=2)
fig.update_layout(
    title=(
        "Sixty of the evaluation paths, price and volatility"
        "<br><sup>Volatility starts at its long-run level and disperses over the option's "
        "life</sup>"
    ),
    height=430,
)
# 显示文字：两幅图按距到期日的天数展示贯穿期权存续期的六十条模拟 Heston 路径。左图以初始现货价为单位绘制价格路径，虚线标出执行价。右图展示相同路径的实际波动率，由标示长期水平的虚线起向外散开。
show_plotly_with_alt(
    fig,
    "Two panels of sixty simulated Heston paths over the option's life, drawn against days to expiry. Left: price paths in units of the initial spot, with a dashed line at the strike. Right: the realised volatility of the same paths, fanning out from a dashed line at its long-run level.",
)

# %% [markdown]
# <a id="3-one-pl-convention-checked-two-ways"></a>
#
# ## 3. 用两种实现核查同一损益口径
#
# 下文比较五种对冲方法，其中三种的损益在 `pfhedge` 之外计算。只有各方法使用同样的损益口径才有比较意义，而两个实现是否真的一致必须经过检验。
#
# 检验方法很直接：以 Black–Scholes Delta 对冲为例，要求 `pfhedge` 同时返回其持仓与算出的损益，再用第 1 节公式根据这些持仓重算损益，两相对照。


# %%
def hedging_pnl(prices: np.ndarray, positions: np.ndarray, strike: float) -> np.ndarray:
    # 中文说明
    # 已对冲空头看涨期权的自融资损益，每条路径一个值。
    """Self-financing P&L of a hedged short call, one value per path."""
    if positions.shape != prices[:, :-1].shape:
        raise ValueError(f"Expected positions shape {prices[:, :-1].shape}, got {positions.shape}")
    previous = np.concatenate([np.zeros((positions.shape[0], 1)), positions[:, :-1]], axis=1)
    hedge_gains = (positions * np.diff(prices, axis=1)).sum(axis=1)
    costs = (np.abs(positions - previous) * prices[:, :-1]).sum(axis=1) * COST_RATE
    return hedge_gains - costs - np.maximum(prices[:, -1] - strike, 0.0)


def hedging_pnl_torch(prices: torch.Tensor, positions: torch.Tensor, strike: float) -> torch.Tensor:
    # 中文说明
    # :func:`hedging_pnl` 的可微版本，供训练循环内部使用。
    """Differentiable version of :func:`hedging_pnl`, used inside the training loop."""
    previous = torch.cat([torch.zeros_like(positions[:, :1]), positions[:, :-1]], dim=1)
    hedge_gains = (positions * (prices[:, 1:] - prices[:, :-1])).sum(dim=1)
    costs = ((positions - previous).abs() * prices[:, :-1]).sum(dim=1) * COST_RATE
    return hedge_gains - costs - torch.relu(prices[:, -1] - strike)


# %%
bs_model = BlackScholes(eval_option).to(DEVICE)
bs_hedger = Hedger(bs_model, bs_model.inputs()).to(DEVICE)

library_pnl = bs_hedger.compute_pl(eval_option).detach().cpu().numpy()
own_pnl = hedging_pnl(
    eval_spot,
    bs_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1],
    PFHEDGE_STRIKE,
)
convention_gap = float(np.abs(library_pnl - own_pnl).max())
assert convention_gap < 1e-5, f"P&L conventions disagree by {convention_gap}"

# 显示文字：在全部 `{N_PATHS:,}` 条评估路径上，以初始现货价为单位，两种实现的一致精度达到 **`{convention_gap:.2e}`**。因此下文的损益无论由哪套代码产生都可比较，第 6 节从零实现的策略也可直接按第二套实现训练，仍能与其他方法对照。
display(
    Markdown(f"""
The two implementations agree to **{convention_gap:.2e}** in units of the initial spot, over
all {N_PATHS:,} evaluation paths. Every P&L below is therefore comparable whichever code
produced it, and the from-scratch hedger in section 6 can be trained against the second
implementation without leaving the comparison.
""")
)


# %% [markdown]
# <a id="reporting-statistics"></a>
#
# ### 报告统计量
#
# 用四个数描述每个损益分布：均值、标准差、按训练目标采用的尾部概率计算的预期损失，以及最差的单条路径结果。后两项反映尾部风险目标所关注的结果，前两项则用于了解以方差为重点时会关注的分布特征；同时列出才能看清区别。


# %%
def pnl_stats(pnl: np.ndarray) -> dict:
    # 中文说明
    # 计算以货币计的损益分布的均值、离散度与两项尾部统计量。
    """Mean, dispersion and two tail statistics of a P&L distribution, in currency."""
    scaled = np.asarray(pnl) * SPOT
    cutoff = np.percentile(scaled, 100 * EXPECTED_SHORTFALL_Q)
    return {
        "mean": float(np.mean(scaled)),
        "std": float(np.std(scaled)),
        "expected_shortfall": float(np.mean(scaled[scaled <= cutoff])),
        "worst_path": float(np.min(scaled)),
    }


# %% [markdown]
# <a id="4-two-analytical-baselines"></a>
#
# ## 4. 两个解析基准
#
# **Black–Scholes Delta** 在每次调仓时持有 $\Phi(d_1)$ 单位标的。对恒定波动率的标的，若能够连续、免费地调仓，这种对冲将实现精确复制。各交易台描述对冲策略时也常以它为参照。它没有考虑交易成本，因而需要承担其调仓规则实际造成的全部成本。
#
# **Whalley–Wilmott** 延续这一思路，但纳入了交易摩擦。在小成本极限下，它推导出 Delta 周围的一段区间，区间内交易带来的收益不值得付出成本：只要当前对冲头寸在区间内，就保持不变；一旦越界，就调整回最近边界。成本率越高，区间越宽；风险厌恶参数越高，区间越窄。这给出了一个解析解，对应的正是学习型对冲策略用数值方法寻找的同一个取舍。

# %%
ww_criterion = ExpectedShortfall(EXPECTED_SHORTFALL_Q).to(DEVICE)
ww_model = WhalleyWilmott(eval_option, a=WHALLEY_WILMOTT_RISK_AVERSION).to(DEVICE)
ww_hedger = Hedger(ww_model, ww_model.inputs(), criterion=ww_criterion).to(DEVICE)

pnl = {
    "Black-Scholes delta": library_pnl,
    "Whalley-Wilmott": ww_hedger.compute_pl(eval_option).detach().cpu().numpy(),
}

# %% [markdown]
# <a id="5-the-deep-hedger"></a>
#
# ## 5. 深度对冲策略
#
# `pfhedge` 的 `Hedger` 封装了一个将状态映射为持仓的网络。状态包含四个数值：标的价格与执行价之比的对数（**对数价内程度**）、距到期的剩余时间、当前波动率，以及进入本步时持有的头寸。整条路径的推演过程都可微，因此可以直接将终端损益的尾部损失反向传播至网络权重。训练过程不使用 Delta、复制论证或定价公式。
#
# <a id="three-seeds-and-a-selection-made-before-the-evaluation-set-is-touched"></a>
#
# ### 三个训练种子，在接触评估集之前作出选择
#
# 每次训练都是从随机初始化与路径抽样共同决定的分布中抽取一次。这里分别用各自的一组路径进行三次训练，选出验证集预期尾部损失（ES）居中的那次训练所得的模型，用于后续评估。验证路径专为这次选择而抽取，仅用于选模型。因此，下文报告的每个数值都来自另一组路径，这组路径既未参与训练，也未参与选择要报告的模型。


# %%
def build_deep_hedger() -> Hedger:
    # 中文说明
    # 以预期尾部损失（ES）为训练准则的四输入多层感知机。
    """A four-input multilayer perceptron trained against the expected-shortfall criterion."""
    return Hedger(
        model=MultiLayerPerceptron(in_features=4, out_features=1),
        inputs=["log_moneyness", "time_to_maturity", "volatility", "prev_hedge"],
        criterion=ExpectedShortfall(EXPECTED_SHORTFALL_Q).to(DEVICE),
    ).to(DEVICE)


# %%
seed_runs = []
for seed in TRAINING_SEEDS:
    # 显示文字：正在训练 pfhedge 深度对冲策略，种子 `{seed}`……
    print(f"Training pfhedge deep hedger, seed {seed}...")
    seed_hedger = build_deep_hedger()
    seed_hedger.fit(train_options[seed], n_epochs=N_EPOCHS, n_paths=N_PATHS, verbose=False)
    validation_stats = pnl_stats(seed_hedger.compute_pl(validation_option).detach().cpu().numpy())
    seed_runs.append({"seed": seed, "hedger": seed_hedger, "validation": validation_stats})

# %%
seed_summary = pl.DataFrame(
    [
        {
            "Training seed": run["seed"],
            "Validation mean": round(run["validation"]["mean"], 4),
            "Validation std": round(run["validation"]["std"], 4),
            "Validation expected shortfall": round(run["validation"]["expected_shortfall"], 4),
            "Validation worst path": round(run["validation"]["worst_path"], 4),
        }
        for run in seed_runs
    ]
).sort("Training seed")

median_es = float(seed_summary["Validation expected shortfall"].median())
representative_seed = int(
    seed_summary.with_columns(
        (pl.col("Validation expected shortfall") - median_es).abs().alias("distance")
    ).sort("distance", "Training seed")["Training seed"][0]
)
deep_hedger = next(run["hedger"] for run in seed_runs if run["seed"] == representative_seed)
pnl["Deep hedging (pfhedge)"] = deep_hedger.compute_pl(eval_option).detach().cpu().numpy()

# 显示文字：选入后续评估的种子：`{representative_seed}`
print(f"Carried forward: seed {representative_seed}")
seed_summary

# %% [markdown]
# <a id="6-the-same-idea-from-scratch"></a>
#
# ## 6. 从零实现同一思路
#
# 上面的库调用封装了深度对冲的三个组成部分，值得亲手实现一次。网络是普通的多层感知机。策略沿每条路径逐步推演，将每一步得到的持仓作为下一步的输入。先用第 3 节核查过的同一个函数计算各条路径的终端损益，再用这些损益的预期尾部损失（ES）作为训练损失。这三部分就绪后，用常规的 Adam 循环即可训练。
#
# 这一实现与其他方法使用相同的 Heston 路径进行训练和评估，因此它在比较表中的结果可与其他各行直接对照。它与 `pfhedge` 对冲策略的差异仅在于具体实现可以自行选择的细节，包括各层宽度、初始化方式、输出层的非线性函数，以及如何在一个批次内估计损失分布的尾部。

# %% [markdown]
# <a id="the-network"></a>
#
# ### 网络
#
# 网络有三层，输出接 sigmoid。sigmoid 将头寸限制在 $[0, 1]$ 内，恰好是看涨期权 Delta 的范围。`pfhedge` 网络没有这一约束，这是二者最明显的结构差异。


# %%
class FromScratchHedger(nn.Module):
    # 中文说明
    # 将（对数价内程度、剩余期限、波动率、上一持仓）映射为新持仓。
    """Maps (log moneyness, time to maturity, volatility, previous position) to a position."""

    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


# %% [markdown]
# <a id="the-rollout"></a>
#
# ### 路径推演
#
# 每个调仓日选择一个头寸，上一期头寸作为本期输入。由于每次的头寸都是下一次决策的输入，无法沿时间维完全向量化循环。正是这种依赖使任务成为控制问题，区别于单步回归。


# %%
def rollout(model: nn.Module, spot: torch.Tensor, volatility: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # 各区间持有的头寸，数组形状为 (n_paths, n_steps)。
    """Positions held over each interval, shaped (n_paths, n_steps)."""
    n_paths, n_times = spot.shape
    position = torch.zeros(n_paths, device=spot.device)
    positions = []
    for t in range(n_times - 1):
        features = torch.stack(
            [
                torch.log(spot[:, t] / PFHEDGE_STRIKE),
                torch.full_like(spot[:, t], MATURITY - t * DT),
                volatility[:, t],
                position,
            ],
            dim=1,
        )
        position = model(features).squeeze(1)
        positions.append(position)
    return torch.stack(positions, dim=1)


def expected_shortfall_loss(pnl: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # 计算损益张量的预期尾部损失（ES），用作要最小化的损失。
    """Expected shortfall of a P&L tensor, as a loss to minimise."""
    cutoff = torch.quantile(pnl, EXPECTED_SHORTFALL_Q)
    tail = pnl[pnl <= cutoff]
    return -pnl.mean() if tail.numel() == 0 else -tail.mean()


# %% [markdown]
# <a id="training"></a>
#
# ### 训练
#
# 使用全批量 Adam，在代表性 `pfhedge` 模型所用的同一组训练路径上运行，训练轮数也相同。

# %%
torch.manual_seed(representative_seed)
scratch_model = FromScratchHedger().to(DEVICE)
optimizer = torch.optim.Adam(scratch_model.parameters(), lr=0.01)

scratch_train_option = train_options[representative_seed]
scratch_train_spot = scratch_train_option.ul().spot.to(DEVICE)
scratch_train_vol = scratch_train_option.ul().volatility.to(DEVICE)

training_loss = []
for epoch in range(N_EPOCHS):
    optimizer.zero_grad()
    loss = expected_shortfall_loss(
        hedging_pnl_torch(
            scratch_train_spot,
            rollout(scratch_model, scratch_train_spot, scratch_train_vol),
            PFHEDGE_STRIKE,
        )
    )
    loss.backward()
    optimizer.step()
    training_loss.append(float(loss.detach()))

# 显示文字：从零实现的模型训练完成，共 `{N_EPOCHS}` 轮
print(f"From-scratch training complete over {N_EPOCHS} epochs")

# %%
scratch_model.eval()
with torch.no_grad():
    pnl["Deep hedging (from scratch)"] = (
        hedging_pnl_torch(
            eval_option.ul().spot.to(DEVICE),
            rollout(
                scratch_model,
                eval_option.ul().spot.to(DEVICE),
                eval_option.ul().volatility.to(DEVICE),
            ),
            PFHEDGE_STRIKE,
        )
        .cpu()
        .numpy()
    )

# %% [markdown]
# <a id="the-training-curve"></a>
#
# ### 训练曲线
#
# 训练损失取各条训练路径终端损益的预期尾部损失（ES）。对冲越能减轻左尾损失，训练损失就越低。如果曲线在最后一轮仍在下降，说明是预设的训练轮数决定了训练何时停止。

# %%
fig = go.Figure(
    go.Scatter(
        x=list(range(1, N_EPOCHS + 1)),
        y=training_loss,
        line=dict(color=COLORS["blue"], width=2),
    )
)
# 显示文字：各训练轮次的训练路径预期尾部损失（ES）
# 显示文字：预期尾部损失（ES，以初始现货价为单位）
fig.update_layout(
    title="Expected shortfall of the training paths, by epoch",
    xaxis_title="Epoch",
    yaxis_title="Expected shortfall (units of initial spot)",
    height=380,
)
# 显示文字：单条曲线展示从零实现的对冲策略的训练损失随训练轮次的变化。该损失是训练路径损益的预期尾部损失（ES）。
show_plotly_with_alt(
    fig,
    "A single line of the from-scratch hedger's training loss, the expected shortfall of the training paths' profit and loss, against the epoch number.",
)

# %% [markdown]
# <a id="7-a-value-based-baseline"></a>
#
# ## 7. 基于价值的基准
#
# 此前的对冲策略直接学习头寸。基于价值的方法学习的是，在每个状态下，各种头寸*各值多少*，然后贪心选择。本例使用一个紧凑的表格型 Q 学习模型，借鉴 Halperin 的 QLBS 思路：状态是对数价内程度、时间与当前持仓组成的粗网格；动作是零和一之间的十一种离散头寸之一；每步奖励是该步成本的二次函数，
#
# $$R(c) = -c - \lambda c^2$$
#
# 因此成本水平与成本离散程度都会受到惩罚。该基准用于建立直觉，并未复现原论文：奖励采用此处的均值–方差形式，离散网格也特意设得足够粗，以便在笔记本的一节内完成实现。


# %%
MONEYNESS_BINS = np.linspace(-0.3, 0.3, 7)
TIME_BINS = np.linspace(0, 1, 5)
HEDGE_LEVELS = np.linspace(0, 1, 11)
QLBS_RISK_AVERSION = 0.5
QLBS_LEARNING_RATE = 0.1
QLBS_DISCOUNT = 0.99


def state_index(spot_level: float, step: int, position_index: int) -> tuple[int, int, int]:
    # 中文说明
    # 将连续状态分箱并映射到表格网格上。
    """Bin a continuous state onto the tabular grid."""
    moneyness = np.clip(
        np.digitize(np.log(spot_level / PFHEDGE_STRIKE), MONEYNESS_BINS) - 1,
        0,
        len(MONEYNESS_BINS) - 1,
    )
    elapsed = np.clip(np.digitize(step * DT / MATURITY, TIME_BINS) - 1, 0, len(TIME_BINS) - 1)
    return (moneyness, elapsed, position_index)


# %% [markdown]
# 每条路径贡献一遍时序差分更新。探索率随着处理的路径增多而下降，因此前期以随机动作填表，后期通过贪心动作进一步细化。


# %%
def qlbs_update(q_table: np.ndarray, path: np.ndarray, exploration: float) -> None:
    # 中文说明
    # 沿一条价格路径就地执行表格型 Q 学习更新。
    """Apply tabular Q-learning updates along one price path, in place."""
    position_index = len(HEDGE_LEVELS) // 2
    for t in range(len(path) - 1):
        state = state_index(path[t], t, position_index)
        action = (
            np.random.randint(len(HEDGE_LEVELS))
            if np.random.random() < exploration
            else int(np.argmax(q_table[state]))
        )
        step_cost = COST_RATE * abs(HEDGE_LEVELS[action] - HEDGE_LEVELS[position_index]) * path[t]
        step_pnl = step_cost - HEDGE_LEVELS[action] * (path[t + 1] - path[t])
        reward = -step_pnl - QLBS_RISK_AVERSION * step_pnl**2

        if t < len(path) - 2:
            next_state = state_index(path[t + 1], t + 1, action)
            target = reward + QLBS_DISCOUNT * np.max(q_table[next_state])
        else:
            terminal = HEDGE_LEVELS[action] * path[-1] - max(path[-1] - PFHEDGE_STRIKE, 0.0)
            terminal -= COST_RATE * abs(HEDGE_LEVELS[action]) * path[-1]
            target = terminal - QLBS_RISK_AVERSION * terminal**2

        q_table[state + (action,)] += QLBS_LEARNING_RATE * (target - q_table[state + (action,)])
        position_index = action


# %% [markdown]
# 这个基准使用自己的独立路径集训练。如果在同一组路径上训练和评估，Q 表就可能记住已实现的价格。即使采用这里这样粗的网格，它也有能力这样做。

# %%
set_global_seeds(SEED)
qlbs_train_spot = build_option(QLBS_TRAIN_SEED, N_PATHS).ul().spot.detach().cpu().numpy()

q_table = np.zeros((len(MONEYNESS_BINS), len(TIME_BINS), len(HEDGE_LEVELS), len(HEDGE_LEVELS)))
for path_idx, price_path in enumerate(qlbs_train_spot):
    qlbs_update(q_table, price_path, exploration=max(0.1, 1.0 - path_idx / (N_PATHS * 0.5)))

# 显示文字：表格型 Q 学习完成，Q 表形状为 `{q_table.shape}`
print(f"Tabular Q-learning complete; table shape {q_table.shape}")

# %%
qlbs_positions = np.zeros((eval_spot.shape[0], eval_spot.shape[1] - 1))
for path_idx, price_path in enumerate(eval_spot):
    position_index = len(HEDGE_LEVELS) // 2
    for t in range(len(price_path) - 1):
        position_index = int(np.argmax(q_table[state_index(price_path[t], t, position_index)]))
        qlbs_positions[path_idx, t] = HEDGE_LEVELS[position_index]

pnl["Tabular Q-learning"] = hedging_pnl(eval_spot, qlbs_positions, PFHEDGE_STRIKE)

# %% [markdown]
# <a id="8-compare-the-five-hedges"></a>
#
# ## 8. 比较五种对冲方法
#
# <a id="the-distributions"></a>
#
# ### 损益分布
#
# 经验累积分布函数把各路径的损益与结果更差的路径占比对应起来。比较目标在左端，因此这张图很合适：在纵轴任意给定高度，更靠右的曲线在该百分位具有更好的损益；在图底部比较曲线的顺序，就是在比较目标真正在意的尾部。

# %%
COLOR_BY_METHOD = {
    "Black-Scholes delta": COLORS["blue"],
    "Whalley-Wilmott": COLORS["neutral"],
    "Deep hedging (pfhedge)": COLORS["copper"],
    "Deep hedging (from scratch)": COLORS["amber"],
    "Tabular Q-learning": COLORS["slate"],
}

fig = go.Figure()
for name, values in pnl.items():
    ordered = np.sort(np.asarray(values) * SPOT)
    fig.add_trace(
        go.Scatter(
            x=ordered,
            y=np.arange(1, ordered.size + 1) / ordered.size,
            mode="lines",
            name=name,
            line=dict(color=COLOR_BY_METHOD[name], width=2),
        )
    )
fig.add_hline(
    y=EXPECTED_SHORTFALL_Q,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="objective's tail probability",
)
# 显示文字：损益（货币金额，按每单位初始现货价值计）
# 显示文字：结果等于或低于当前值的路径比例
fig.update_layout(
    title=(
        "Cumulative distribution of hedged P&L, all methods on the same paths"
        "<br><sup>At any height, a curve further right had a better outcome at that "
        "percentile</sup>"
    ),
    xaxis_title="P&L (currency, per unit of initial spot value)",
    yaxis_title="Fraction of paths at or below",
    height=480,
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
)
# 显示文字：每种对冲方法对应一条经验累积分布曲线，展示评估路径的终端损益。水平点线标出目标采用的尾部概率。
show_plotly_with_alt(
    fig,
    "One empirical cumulative distribution curve per hedging method over the terminal profit and loss of the evaluation paths, with a dotted horizontal line at the objective's tail probability.",
)

# %% [markdown]
# <a id="the-same-distributions-as-boxes"></a>
#
# ### 用箱线图展示同一批分布
#
# 累积分布曲线将尾部拉开、将中间部分压缩。箱线图则相反。两类图结合起来，既能看出每种方法整体的结果落点，也能看出不利情形下的位置。

# %%
fig = go.Figure()
for name, values in pnl.items():
    fig.add_trace(
        go.Box(
            y=np.asarray(values) * SPOT,
            name=name,
            marker_color=COLOR_BY_METHOD[name],
            boxpoints=False,
            boxmean=True,
        )
    )
# 显示文字：相同评估路径上各方法的对冲损益
# 显示文字：对冲方法
# 显示文字：损益（货币金额）
fig.update_layout(
    title="Hedged P&L by method, on identical evaluation paths",
    xaxis_title="Hedging method",
    yaxis_title="P&L (currency)",
    height=460,
    showlegend=False,
)
# 显示文字：每种对冲方法对应一个箱线图，展示全部评估路径的终端损益，并标出均值。
show_plotly_with_alt(
    fig,
    "A box per hedging method over the terminal profit and loss of every evaluation path, with the mean marked.",
)

# %% [markdown]
# <a id="the-statistics"></a>
#
# ### 统计量

# %%
stats_by_method = {name: pnl_stats(values) for name, values in pnl.items()}
pl.DataFrame(
    [
        {
            "Method": name,
            "Mean P&L": round(stats["mean"], 4),
            "Std dev": round(stats["std"], 4),
            f"Expected shortfall ({EXPECTED_SHORTFALL_Q:.0%})": round(
                stats["expected_shortfall"], 4
            ),
            "Worst path": round(stats["worst_path"], 4),
        }
        for name, stats in stats_by_method.items()
    ]
)

# %% [markdown]
# <a id="9-what-the-hedges-do-on-one-path"></a>
#
# ## 9. 五种方法在同一条路径上怎样对冲？
#
# 统计量说明分布有哪些差异，这里则帮助解释差异为何出现。让五种方法沿同一条路径逐步运行，上图画价格，下图画持仓，使每次对冲变化都能与促使它调整的价格变动对照。

# %%
delta_positions = bs_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1]
ww_positions = ww_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1]
deep_positions = deep_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1]
with torch.no_grad():
    scratch_positions = (
        rollout(
            scratch_model,
            eval_option.ul().spot.to(DEVICE),
            eval_option.ul().volatility.to(DEVICE),
        )
        .cpu()
        .numpy()
    )

positions_by_method = {
    "Black-Scholes delta": delta_positions,
    "Whalley-Wilmott": ww_positions,
    "Deep hedging (pfhedge)": deep_positions,
    "Deep hedging (from scratch)": scratch_positions,
    "Tabular Q-learning": qlbs_positions,
}

# %%
PATH = 0
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price and strike", "Position held"],
    row_heights=[0.35, 0.65],
    vertical_spacing=0.10,
)
fig.add_trace(
    go.Scatter(
        x=time_days,
        y=eval_spot[PATH],
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_hline(
    y=PFHEDGE_STRIKE, line=dict(color=COLORS["neutral"], width=1, dash="dash"), row=1, col=1
)
for name, positions in positions_by_method.items():
    series = np.asarray(positions[PATH], dtype=float)
    if not np.isfinite(series).any():
        continue
    fig.add_trace(
        go.Scatter(
            x=time_days[:-1],
            y=series,
            name=name,
            line=dict(color=COLOR_BY_METHOD[name], width=2),
        ),
        row=2,
        col=1,
    )
# 显示文字：价格／初始现货价
fig.update_yaxes(title_text="Price / initial spot", row=1, col=1)
# 显示文字：标的资产单位数
fig.update_yaxes(title_text="Units of the underlying", row=2, col=1)
# 显示文字：自期初起的天数
fig.update_xaxes(title_text="Days from inception", row=2, col=1)
# 显示文字：同一条评估路径上的五种对冲方法
fig.update_layout(
    title="Five hedges along one evaluation path",
    height=680,
    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
)
# 显示文字：两张纵向排列的图展示同一条评估路径。上图绘制价格，虚线标出执行价。下图展示五种对冲方法在每个区间内持有的头寸。
show_plotly_with_alt(
    fig,
    "Two stacked panels over one evaluation path. Top: the price against a dashed line at the strike. Bottom: the position each of the five hedging methods held over each interval.",
)

# %% [markdown]
# <a id="10-key-takeaways"></a>
#
# ## 10. 要点回顾

# %%
turnover = {
    name: float(
        np.mean(
            np.abs(
                np.diff(
                    np.concatenate(
                        [np.zeros((positions.shape[0], 1)), np.asarray(positions, dtype=float)],
                        axis=1,
                    ),
                    axis=1,
                )
            ).sum(axis=1)
        )
    )
    for name, positions in positions_by_method.items()
}
turnover_lines = "\n".join(
    f"- **{name}**: expected shortfall "
    f"{stats_by_method[name]['expected_shortfall']:.3f}, standard deviation "
    f"{stats_by_method[name]['std']:.3f}, and {turnover[name]:.2f} units of the underlying "
    f"traded over the option's life."
    for name in positions_by_method
)

display(
    Markdown(f"""
{turnover_lines}

**A hedge is a distribution, not a number.** Once rebalancing is discrete and costly, no
strategy makes the P&L constant, and the only honest comparison is between shapes. Two of the
statistics above describe the middle of the distribution and two describe its left tail; a
method can lead on one pair and trail on the other, and reporting only a mean would hide
exactly the difference the objective was chosen to create.

**Train against the measure you report.** The two deep hedgers minimise the expected shortfall
of terminal P&L, so that is the column their training was aimed at. Neither is optimising the
standard deviation, and neither should be expected to lead on it. The analytical baselines
optimise neither: the delta hedge minimises replication error under assumptions this market
violates, and the Whalley-Wilmott band minimises a cost-adjusted objective in the limit of
small costs.

**Turnover is the mechanism, and it is directly observable.** The whole argument for a
cost-aware hedge is that it trades less, which it pays for by carrying more mismatch between
rebalancing dates. The traded quantity above is that mechanism measured; the tail statistic is
whether the exchange was worth making on these paths.

**Verify a shared convention rather than assuming it.** Three of these methods compute their
P&L outside `pfhedge`. Section 3 checks the two implementations against each other on the same
positions, which costs one assertion and is the only thing standing between this comparison and
a table whose rows were computed by different rules.

### Known limitations

- The market is a simulator with a known generating process. There is no model risk, no jump,
  no gap and no liquidity constraint, and the volatility the hedges read is the true volatility
  rather than an estimate of it.
- Fills are assumed at the modelled price with a fixed proportional cost. A real hedge faces a
  bid-ask spread that varies, and it faces it hardest in precisely the states where a cost-aware
  hedge is most likely to need to trade.
- Every method here is evaluated on one set of {N_PATHS:,} paths from one seed. The seed
  selection in section 5 protects the reported numbers from being tuned on them, but it does not
  turn one evaluation draw into a confidence interval.
- The tabular baseline is coarse by construction: {len(MONEYNESS_BINS)} moneyness bins,
  {len(TIME_BINS)} time bins and {len(HEDGE_LEVELS)} positions. It is here for the contrast
  between learning a value and learning a policy, not as a competitive method.

**Next**: `06_inverse_reinforcement_learning` turns the problem around, and asks what objective
a trader was pursuing given only the trades they made.
""")
)
