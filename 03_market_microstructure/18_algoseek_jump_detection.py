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
# <a id="detecting-price-jumps-in-intraday-returns"></a>
#
# # 检测日内收益率中的价格跳跃
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 日内已实现方差包含两种不同过程的贡献：小幅订单流创新持续到来所驱动的连续扩散部分，以及由新闻、预定发布的公告和大宗交易驱动的离散跳跃部分。本笔记本使用 AlgoSeek 的纳斯达克 100 成分股分钟柱线分离这两部分，用双幂变差（Barndorff-Nielsen 与 Shephard，2004）估计连续部分，并用 Lee–Mykland（2008）非参数检验定位各次跳跃发生的时刻。所得日度特征包括跳跃次数、带符号的跳跃方差，以及跳跃方差占已实现方差的比例。这些特征直接用于第 7 章按条件生成标签和第 8 章构造波动率状态特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用双幂变差将每日已实现方差分解为连续部分和跳跃部分。
# - 应用 Lee–Mykland 检验，以避免信息泄漏且考虑了多重检验的临界值标记单次跳跃。
# - 量化跳跃在日内各时段以及整个交易年度内的集中程度。
# - 说明为何朴素的 |z|>k 阈值会在低波动状态下过度检出跳跃，在高波动状态下漏检跳跃。
# - 按证券、按交易日生成可直接用于后续特征工程的跳跃特征面板。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 3.5 节，*检测日内收益率中的价格跳跃*。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - AlgoSeek TAQ 分钟柱线按 Hive 分区存放在 `data/equities/market/nasdaq100/minute_bars/year=YYYY/month=MM.parquet`，通过 `load_nasdaq100_bars` 加载。
# - 配套笔记本 `13_algoseek_minute_bars_eda` 介绍原始柱线数据中的微观结构字段。

# %%
# 中文说明
# 在 AlgoSeek 分钟柱线上应用 Lee–Mykland 跳跃检验。
"""Lee–Mykland jump detection on AlgoSeek minute bars."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import norm

from data import load_nasdaq100_bars
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明的参数
#
# `SYMBOLS` 指定三只纳斯达克 100 成分股。AlgoSeek 保存各证券当时所用的代码，因此 2020 年的 Meta 数据标为 "FB"，到 2022 年才改称 "META"。若用后来的代码查询较早日期，结果将为空。
#
# `BAR_MINUTES` 指定采样频率。柱线要短到不会把跳跃与周围的扩散一起平均掉，又要长到足以避免买卖价反弹主导收益率。
#
# `LEE_MYKLAND_K` 是估计局部波动率的窗口长度，单位为柱。检验问的是一次收益变化相对于*附近时段*的波动是否过大，因此窗口要足够长以估计波动率，也要足够短以保持局部性。
#
# `JUMP_ALPHA` 是对整个交易时段设定的显著性水平。一天有几十根柱线，若对每一根独立使用这个水平，单凭偶然每天便会标出多次。下方计算的阈值针对整段交易时段的整体误报概率。只有当波动率估计窗口变长时，实际概率才趋近目标水平；第 3 节衡量使用 `LEE_MYKLAND_K` 时相差多少。

# %% tags=["parameters"]
SYMBOLS = ["AMD", "AMZN", "FB"]
START_DATE = "2020-01-01"
END_DATE = "2020-12-31"
BAR_MINUTES = 5  # 柱线频率，单位为分钟。
LEE_MYKLAND_K = 12  # 时段内的局部波动率窗口；5 分钟柱线下约为 60 分钟。
JUMP_ALPHA = 0.01  # 每日跳跃检验的族错误率显著性水平。
NAIVE_Z_THRESHOLD = 4.0  # 朴素比较规则：|return / rolling_std| > NAIVE_Z 时标记。

# %%
OUTPUT_DIR = get_output_dir(3, "jump_features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 双幂变差的理论常数：若 Z ~ N(0,1)，则 E[|Z|] = sqrt(2/pi)。
MU1 = math.sqrt(2.0 / math.pi)
BARS_PER_DAY = (16 - 9.5) * 60 // BAR_MINUTES  # 常规时段按 5 分钟采样时共 78 根柱线。

# %% [markdown]
# <a id="1-load-minute-bars-and-compute-log-returns"></a>
#
# ## 1. 载入分钟柱线并计算对数收益率
#
# 只使用美东时间 09:30–16:00 的常规时段，避免延长时段中陈旧的报价破坏双幂变差与 Lee–Mykland 检验所依赖的扩散假设。对数收益率按证券和交易日分别计算，避免跨越隔夜缺口；隔夜缺口表现得像跳跃，却不是日内推断的对象。

# %%
bars = (
    load_nasdaq100_bars(
        frequency=f"{BAR_MINUTES}m",
        symbols=SYMBOLS,
        start_date=START_DATE,
        end_date=END_DATE,
        regular_hours=True,
    )
    .sort(["symbol", "timestamp"])
    .with_columns(date=pl.col("timestamp").dt.date())
)
per_symbol_days = bars.group_by("symbol").agg(n_days=pl.col("date").n_unique())
missing = [s for s in SYMBOLS if s not in set(per_symbol_days["symbol"].to_list())]
if missing:
    raise ValueError(
        f"load_nasdaq100_bars returned zero rows for {missing}; check the ticker "
        f"history (e.g. FB→META in mid-2022) against the date window."
    )
max_days = per_symbol_days["n_days"].max()
short = per_symbol_days.filter(pl.col("n_days") < 0.5 * max_days)
if short.height:
    raise ValueError(
        f"Coverage gap: {short.to_dicts()} cover <50% of the longest-symbol session "
        f"count ({max_days}); a window-shift bug may have left a ticker partially "
        f"unavailable in the requested range."
    )

returns = bars.with_columns(
    log_return=(pl.col("close").log() - pl.col("close").log().shift(1)).over(["symbol", "date"]),
).drop_nulls("log_return")

# 显示文字：已载入的柱线：`{bars.height:,}`；证券数：`{returns['symbol'].n_unique()}`
print(f"Bars loaded: {bars.height:,}  symbols: {returns['symbol'].n_unique()}")
# 显示文字：交易日数：`{returns['date'].n_unique():,}`；每日目标柱数：`{int(BARS_PER_DAY)}`
print(f"Trading days: {returns['date'].n_unique():,}  bars/day target: {int(BARS_PER_DAY)}")

# %% [markdown]
# <a id="2-realized-variance-and-bipower-variation"></a>
#
# ## 2. 已实现方差与双幂变差
#
# 对于交易日 $d$，设其有 $n$ 个日内对数收益率 $r_1, \dots, r_n$，已实现方差为
# $$\mathrm{RV}_d = \sum_{i=1}^{n} r_i^2,$$
# 它是总二次变差的一致估计量，既计入连续部分，*也计入*跳跃幅度的平方。双幂变差为
# $$\mathrm{BV}_d = \mu_1^{-2} \sum_{i=2}^{n} |r_i| \, |r_{i-1}|, \qquad \mu_1 = \sqrt{2/\pi},$$
# 它对跳跃稳健：一个特别大的 $|r_i|$ 只与附近的较小值相乘，贡献很小。因此差额
# $\max(\mathrm{RV}_d - \mathrm{BV}_d, 0)$ 就估计出交易日 $d$ 的跳跃方差。

# %%
daily = (
    returns.group_by(["symbol", "date"])
    .agg(
        rv=(pl.col("log_return") ** 2).sum(),
        bv=(pl.col("log_return").abs() * pl.col("log_return").abs().shift(1)).sum() / (MU1**2),
        n_bars=pl.len(),
    )
    .with_columns(
        jump_var=(pl.col("rv") - pl.col("bv")).clip(lower_bound=0.0),
        jump_share_rv=((pl.col("rv") - pl.col("bv")).clip(lower_bound=0.0) / pl.col("rv")).clip(
            0, 1
        ),
    )
)
# 显示文字：证券－交易日数：`{daily.height:,}`；证券数：`{daily['symbol'].n_unique()}`
print(f"Symbol-days: {daily.height:,}  symbols: {daily['symbol'].n_unique()}")

# %% [markdown]
# 跨证券和交易日来看，跳跃方差占比呈右偏分布。多数日子几乎只有扩散（RV ≈ BV，跳跃占比接近零），但偶发的跳跃日会形成很厚的右尾。经验累积分布函数清楚展示这一集中效应：中位数交易日的方差很少来自跳跃，最高十分位的交易日却可能有很大一部分来自跳跃。

# %%
fig, ax = plt.subplots(figsize=(8, 4))
sym_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]
for sym, color in zip(SYMBOLS, sym_colors):
    shares = daily.filter(pl.col("symbol") == sym)["jump_share_rv"].sort().to_numpy()
    ecdf = np.arange(1, len(shares) + 1) / len(shares)
    ax.step(shares * 100, ecdf, where="post", label=sym, lw=1.6, color=color)
ax.axhline(0.5, color=COLORS["neutral"], ls="--", lw=0.8)
# 显示文字：跳跃占已实现方差的比例（%）
ax.set_xlabel("Jump share of realized variance (%)")
# 显示文字：证券－交易日累计占比
ax.set_ylabel("Cumulative fraction of symbol-days")
# 显示文字：各证券的跳跃方差占比
ax.set_title("Jump share of realized variance, by symbol")
ax.legend(title="Symbol")
# 显示文字：每只证券对应一条从零逐级升至一的累积分布曲线。横轴是证券在单日的已实现方差中可归因于跳跃的比例，纵轴是在该值及以下的证券－交易日占比；水平虚线标出中位数。
show_with_alt(
    fig,
    "A cumulative distribution curve per symbol, stepping from zero to one, plotting the share of a symbol-day's realized variance attributed to jumps along the horizontal axis against the fraction of symbol-days at or below it, with a dashed horizontal line at the median.",
)

# %% [markdown]
# 年化后的 BV 给出各只股票连续波动率的基础水平。跳跃方差占比则说明全年总已实现方差中有多少可归因于离散跳跃，而非扩散。

# %%
annual_summary = (
    daily.group_by("symbol")
    .agg(
        rv_annual=pl.col("rv").sum(),
        bv_annual=pl.col("bv").sum(),
        jump_var_annual=pl.col("jump_var").sum(),
    )
    .with_columns(
        jump_share_annual=pl.col("jump_var_annual") / pl.col("rv_annual"),
        cont_vol_annual=(pl.col("bv_annual").sqrt()),
        rv_vol_annual=(pl.col("rv_annual").sqrt()),
    )
    .sort("symbol")
)
annual_summary

# %% [markdown]
# <a id="3-the-leemykland-jump-test"></a>
#
# ## 3. Lee–Mykland 跳跃检验
#
# Lee 与 Mykland（2008）构造了一种能将跳跃定位到具体柱线的检验。对于一个含 $n$ 根柱线的交易时段，他们为其中第 $i$ 根柱线构造标准化统计量
# $$L_i = \frac{r_i}{\hat\sigma_i}, \qquad
#   \hat\sigma_i^2 = \frac{1}{K-2}\sum_{j=i-K+2}^{i-1} |r_j|\,|r_{j-1}|,$$
# 其中，$\hat\sigma_i$ 是局部双幂波动率，估计窗口取自*同一交易时段*内此前的 $K$ 个收益率。它能适应日内波动状态的缓慢变化，也对检验所要识别的跳跃具有稳健性。按交易时段构建窗口可以避免跨越隔夜缺口。隔夜缺口的表现类似跳跃，一旦纳入窗口，就会污染每天最初 $K$ 根柱线的检验统计量所用的分母，即局部波动率估计值。这样处理的代价是每个时段最初的 $K-1$ 根柱线无法直接检验。
#
# 在第 $i$ 根柱线无跳跃的原假设及连续扩散的备择假设下，整个交易时段内的 $\max_i |L_i|$ 收敛到 Gumbel 分布。在显著性水平 $\alpha$ 下，拒绝规则为
# $$|L_i| > S_n \beta^*(\alpha) + C_n, \qquad
#   C_n = \frac{(2\log n)^{1/2}}{\mu_1} - \frac{\log\pi + \log\log n}{2\mu_1 (2\log n)^{1/2}}, \;
#   S_n = \frac{1}{\mu_1 (2\log n)^{1/2}},$$
# 其中 $\beta^*(\alpha) = -\log(-\log(1-\alpha))$。依赖于 $n$ 的常数已计入多重检验的影响，无需另行采用 Bonferroni 校正。Lee 与 Mykland 建议取 $K \approx \sqrt n$（每天有 78 根 5 分钟柱线时约为 9）。这里采用略偏保守的窗口 $K = 12$。
#
# Gumbel 极限假定局部波动率已知。取 $K = 12$ 时，局部波动率由十个成对乘积估计，估计值常常远低于真实水平。因此，统计量的尾部远厚于极限分布，检验标记的柱线也远多于 $\alpha$ 所暗示的数量。统计真实数据中的标记数后，我们用模拟来衡量实际误报率。


# %%
def gumbel_threshold(n: int, alpha: float) -> float:
    # 中文说明
    # 计算每个时段有 n 根柱线、显著性水平为 alpha 时的 Lee–Mykland 临界值。
    """Lee–Mykland critical value for n bars per session at level alpha."""
    c_n = (np.sqrt(2 * np.log(n)) / MU1) - (np.log(np.pi) + np.log(np.log(n))) / (
        2 * MU1 * np.sqrt(2 * np.log(n))
    )
    s_n = 1.0 / (MU1 * np.sqrt(2 * np.log(n)))
    beta_star = -np.log(-np.log(1 - alpha))
    return s_n * beta_star + c_n


def lee_mykland_jumps_session(rets: pl.DataFrame, k: int, threshold: float) -> pl.DataFrame:
    # 中文说明
    # 按（symbol, date）分别应用 Lee–Mykland（2008）检验，使含 K-2 个成对乘积的滚动窗口只使用同一交易时段的柱线。
    #
    # 函数返回在输入表基础上追加了 L_stat、sigma_local 和 is_jump 三列的数据表。每个时段最初的 K-1 根柱线缺少足够的时段内历史数据，因此其 sigma_local 为 NaN，is_jump=False。
    """Apply Lee–Mykland (2008) per (symbol, date) so the rolling window
    of K-2 pair products is built only from same-session bars.

    Returns the input frame with three columns appended: L_stat,
    sigma_local, is_jump. The first K-1 bars of each session have NaN
    sigma_local (no within-session history yet) and is_jump=False.
    """
    sessions: list[pl.DataFrame] = []
    for (_sym, _date), session in rets.group_by(["symbol", "date"], maintain_order=True):
        r = session["log_return"].to_numpy()
        n_obs = r.shape[0]
        sigma_hat = np.full(n_obs, np.nan)
        if n_obs >= k:
            abs_r = np.abs(r)
            # pair_prod[j] = |r_{j}| * |r_{j-1}| for j = 1 .. n_obs-1, same-session
            pair_prod = abs_r[1:] * abs_r[:-1]
            ps_cum = np.concatenate(([0.0], np.cumsum(pair_prod)))
            # 对第 i 根柱（i >= k-1，下标从 0 起），窗口取 pair_prod[i-k+1 .. i-2]，共 k-2 项，结束于第 i-1 根柱。首根可检验柱的下标为 k-1，因此每个时段开头恰有 K-1 根的 sigma_local 为 NaN。
            idx = np.arange(k - 1, n_obs)
            sigma_sq = (ps_cum[idx - 1] - ps_cum[idx - k + 1]) / (k - 2)
            sigma_hat[idx] = np.sqrt(np.maximum(sigma_sq, 0.0))
        # sigma_local 为 NaN 时，L 也为 NaN，比较结果自然为 False，无需另设判断。
        L = r / sigma_hat
        sessions.append(
            session.with_columns(
                L_stat=pl.Series(L),
                sigma_local=pl.Series(sigma_hat),
                is_jump=pl.Series(np.abs(L) > threshold),
            )
        )
    return pl.concat(sessions)


# %% [markdown]
# 临界值取决于每个时段的柱数，因为检验的柱越多，偶然出现一次大收益的机会就越多。这里按时段长度的中位数统一计算一次临界值，所有证券、所有柱线均与同一阈值比较，避免某证券的时段略长就面临稍严的检验。

# %%
n_per_session = returns.group_by(["symbol", "date"]).len()["len"].to_numpy()
N_PER_SESSION = int(np.median(n_per_session))
threshold_used = gumbel_threshold(N_PER_SESSION, JUMP_ALPHA)
flagged = lee_mykland_jumps_session(returns, k=LEE_MYKLAND_K, threshold=threshold_used)
jumps = flagged.filter(pl.col("is_jump"))
# 显示文字：每个交易时段的柱数（中位数）：`{N_PER_SESSION}`
print(f"Bars per session (median): {N_PER_SESSION}")
# 显示文字：α=`{JUMP_ALPHA}` 时的 Lee–Mykland 临界值：`{threshold_used:.3f}`
print(f"Lee–Mykland critical value at α={JUMP_ALPHA}: {threshold_used:.3f}")
# 显示文字：共在 `{flagged['symbol'].n_unique()}` 只证券上标出 `{jumps.height:,}` 次跳跃
print(f"Jumps flagged: {jumps.height:,} across {flagged['symbol'].n_unique()} symbols")
jumps_per_symbol_day = jumps.height / max(1, flagged.group_by(["symbol", "date"]).len().height)
# 显示文字：每个证券－交易日的跳跃数：`{jumps_per_symbol_day:.2f}`
print(f"Jumps per symbol-day: {jumps_per_symbol_day:.2f}")

# %% [markdown]
# <a id="how-often-the-test-fires-on-sessions-without-jumps"></a>
#
# ### 没有跳跃的交易时段中，检验会触发多少次？
#
# 拒绝规则按渐近分布校准。实际窗口和时段长度有限，对应的误报率需要实测。下方用恒定波动率、没有跳跃的高斯收益模拟多个交易时段，并应用相同的函数、阈值与窗口。在这些时段标出的每个跳跃都是误报；至少有一次误报的时段占比就是实际族错误率，可与目标 `JUMP_ALPHA` 对比。

# %%
N_NULL_SESSIONS = 5_000
null_rng = np.random.default_rng(7)
null_returns = pl.DataFrame(
    {
        "symbol": "NULL",
        "date": np.repeat(np.arange(N_NULL_SESSIONS), N_PER_SESSION),
        "log_return": null_rng.standard_normal(N_NULL_SESSIONS * N_PER_SESSION),
    }
)
null_flags = (
    lee_mykland_jumps_session(null_returns, k=LEE_MYKLAND_K, threshold=threshold_used)
    .group_by("date")
    .agg(pl.col("is_jump").sum())["is_jump"]
    .to_numpy()
)
null_flags_per_session = float(null_flags.mean())
null_family_wise_rate = float((null_flags > 0).mean())
# 显示文字：模拟的无跳跃时段：`{N_NULL_SESSIONS:,}` 个，每个含 `{N_PER_SESSION}` 个收益观测
print(f"Jump-free sessions simulated: {N_NULL_SESSIONS:,} of {N_PER_SESSION} returns")
# 显示文字：每个无跳跃时段的平均标记数：`{null_flags_per_session:.2f}`
print(f"Flags per jump-free session: {null_flags_per_session:.2f}")
# 显示文字：至少有一次标记的无跳跃时段占比：`{null_family_wise_rate:.1%}`（目标 α = `{JUMP_ALPHA:.0%}`）
print(
    f"Jump-free sessions with at least one flag: {null_family_wise_rate:.1%} "
    f"(target α = {JUMP_ALPHA:.0%})"
)
# 显示文字：每个证券－交易日的实际数据标记数中，超出无跳跃基准的是 `{jumps_per_symbol_day - null_flags_per_session:.2f}`，总数为 `{jumps_per_symbol_day:.2f}`
print(
    f"Real-data jumps per symbol-day above the jump-free rate: "
    f"{jumps_per_symbol_day - null_flags_per_session:.2f} of {jumps_per_symbol_day:.2f}"
)

# %% [markdown]
# 在当前窗口下，至少一根柱线被误标的无跳跃时段比例远高于阈值所针对的 `JUMP_ALPHA`。因此，实际数据中的相当一部分标记，即使没有跳跃也会出现。此时的计数适合在同一规则下比较不同证券、交易日或时段，不能直接估算真正发生了多少次跳跃。加长窗口可缩小超额误报，但代价是每个交易日开始时有更多柱线无法检验。

# %% [markdown]
# <a id="4-how-often-do-jumps-fire-and-how-big-are-they"></a>
#
# ## 4. 跳跃检验多久触发一次，检出的跳跃幅度有多大？
#
# 对一只证券而言，一个普通交易日通常只有几根柱线会触发检验、拒绝原假设。有预定消息发布的交易日，拒绝次数通常明显更多。相应柱线的对数收益率以正负号区分向上和向下的意外变动，其绝对值反映变动幅度。

# %%
daily_jump_counts = (
    flagged.group_by(["symbol", "date"]).agg(
        jump_count=pl.col("is_jump").sum(),
        signed_jump_var=pl.when(pl.col("is_jump"))
        .then(pl.col("log_return") ** 2 * pl.col("log_return").sign())
        .otherwise(0.0)
        .sum(),
    )
).join(
    daily.select("symbol", "date", "rv", "bv", "jump_var", "jump_share_rv"), on=["symbol", "date"]
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sym_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]
for sym, color in zip(SYMBOLS, sym_colors):
    counts = daily_jump_counts.filter(pl.col("symbol") == sym)["jump_count"].to_numpy()
    axes[0].hist(counts, bins=range(0, int(counts.max()) + 2), alpha=0.5, label=sym, color=color)
# 显示文字：每天 Lee–Mykland 检出的跳跃次数
axes[0].set_xlabel("Lee–Mykland jumps per day (count)")
# 显示文字：交易日数
axes[0].set_ylabel("Trading days")
# 显示文字：每个交易日 Lee–Mykland 检出的跳跃
axes[0].set_title("Lee-Mykland jumps detected per trading day")
axes[0].legend(title="Symbol")

# 每个时段开头几根柱的窗口尚未填满，局部波动率没有定义。这些收益率经标准化后为 NaN，在此显式剔除。
all_z_raw = (flagged["log_return"] / flagged["sigma_local"]).to_numpy()
all_z = all_z_raw[np.isfinite(all_z_raw)]
filt = flagged.filter(~pl.col("is_jump"))
filt_z_raw = (filt["log_return"] / filt["sigma_local"]).to_numpy()
filt_z = filt_z_raw[np.isfinite(filt_z_raw)]
qs = np.linspace(0.001, 0.999, 200)
norm_q = norm.ppf(qs)
# 显示文字：全部收益率
axes[1].scatter(
    norm_q, np.quantile(all_z, qs), s=10, alpha=0.7, label="All returns", color=COLORS["blue"]
)
axes[1].scatter(
    norm_q, np.quantile(filt_z, qs), s=10, alpha=0.7, label="Jump-filtered", color=COLORS["amber"]
)
axes[1].plot([-4, 4], [-4, 4], ls="--", lw=0.8, color=COLORS["neutral"])
axes[1].set_xlim(-4, 4)
axes[1].set_ylim(-8, 8)
# 显示文字：理论分位数，N(0,1)（标准差单位）
axes[1].set_xlabel("Theoretical quantile, N(0,1) (std. dev.)")
# 显示文字：经验分位数（标准差单位）
axes[1].set_ylabel("Empirical quantile (std. dev.)")
# 显示文字：标准化收益率与正态分布的比较：保留和剔除已标记跳跃
axes[1].set_title("Standardized returns against the normal, with and without flagged jumps")
axes[1].legend()
# 显示文字：图分为左右两幅。左图是叠加直方图，每只证券对应一个系列，展示各交易日检出的跳跃次数。右图是将标准化收益率与标准正态分布比较的分位数－分位数图。一组使用全部收益率，另一组剔除被标记为跳跃的柱线，只使用剩余收益率。图中还绘有一条四十五度参考虚线。
show_with_alt(
    fig,
    "Two panels. The left is an overlaid histogram, one series per symbol, of how many jumps were detected per trading day. The right is a quantile-quantile plot of standardized returns against the standard normal, with one series for all returns and another for returns with flagged jumps removed, and a dashed forty-five degree reference line.",
)

# %% [markdown]
# <a id="5-jumps-cluster-in-time-of-day"></a>
#
# ## 5. 跳跃在日内时段上聚集
#
# 开盘初段和收盘时价格发现最集中：开盘竞价吸收隔夜发布的消息，收盘前的再平衡订单也会引起剧烈变动。将窗口限制在当日后，每个交易日最初 `LEE_MYKLAND_K - 1` 根柱（约 55 分钟）无法检测。因此，对“开盘后最初 30 分钟”的检出能力有限；这里报告可检验窗口内的占比，并观察检验可以完整覆盖的临近收盘时段是否出现上升。

# %%
tod = flagged.filter(pl.col("is_jump")).with_columns(
    minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
    + pl.col("timestamp").dt.minute()
)
tod_hist = tod.group_by("minute_of_day").len().sort("minute_of_day")
all_minutes = (
    flagged.with_columns(
        minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
        + pl.col("timestamp").dt.minute()
    )
    .group_by("minute_of_day")
    .len()
    .rename({"len": "all_bars"})
    .sort("minute_of_day")
)
tod_rate = tod_hist.join(all_minutes, on="minute_of_day", how="right").with_columns(
    rate_per_1k=pl.col("len").fill_null(0) / pl.col("all_bars") * 1000
)
share_first_30 = tod.filter(pl.col("minute_of_day") < 9 * 60 + 30 + 30).height / tod.height
share_last_30 = tod.filter(pl.col("minute_of_day") >= 16 * 60 - 30).height / tod.height
# 显示文字：开盘后前 30 分钟的跳跃占比：`{share_first_30:.1%}`
print(f"Share of jumps in first 30 min: {share_first_30:.1%}")
# 显示文字：收盘前最后 30 分钟的跳跃占比：`{share_last_30:.1%}`
print(f"Share of jumps in last 30 min:  {share_last_30:.1%}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.bar(
    tod_rate["minute_of_day"].to_numpy() / 60,
    tod_rate["rate_per_1k"].to_numpy(),
    width=BAR_MINUTES / 60.0,
    edgecolor="none",
    color=COLORS["blue"],
)
# 显示文字：当日钟点（美东时间）
ax.set_xlabel("Hour of day (ET)")
# 显示文字：每 1,000 根柱线的跳跃数
ax.set_ylabel("Jumps per 1,000 bars")
# 显示文字：各时段的跳跃检出率
ax.set_title("Jump rate by time of day")
ax.axvspan(9.5, 10.0, alpha=0.12, color=COLORS["neutral"])
ax.axvspan(15.5, 16.0, alpha=0.12, color=COLORS["neutral"])
# 显示文字：横轴为交易时段内的钟点，图中展示当天不同时刻检出跳跃的频率。
show_with_alt(
    fig,
    "A chart of the rate at which jumps are detected against time of day across the trading session.",
)

# %% [markdown]
# <a id="6-variance-decomposition-over-the-year"></a>
#
# ## 6. 全年方差分解
#
# 将连续部分（双幂变差）与跳跃方差按时间堆叠，可以看到跳跃的贡献呈间歇性：多数交易日的跳跃方差很小或为零，财报、宏观数据公布及压力时期附近偶尔成簇出现。

# %%
fig, ax = plt.subplots(figsize=(11, 4))
focus = daily.filter(pl.col("symbol") == SYMBOLS[0]).sort("date").to_pandas()
# 显示文字：连续成分（BV）
ax.fill_between(
    focus["date"], 0, focus["bv"], alpha=0.7, color=COLORS["neutral"], label="Continuous (BV)"
)
# 显示文字：跳跃方差（RV − BV）
ax.fill_between(
    focus["date"],
    focus["bv"],
    focus["bv"] + focus["jump_var"],
    alpha=0.85,
    color=COLORS["amber"],
    label="Jump variance (RV − BV)",
)
# 显示文字：日期（2020 年）
ax.set_xlabel("Date (2020)")
# 显示文字：每日已实现方差（对数收益率平方和）
ax.set_ylabel("Daily realized variance (sum of squared log returns)")
# 显示文字：`{SYMBOLS[0]}`：每日跳跃方差与扩散方差的时间变化
ax.set_title(f"{SYMBOLS[0]}: daily jump and diffusive variance over time")
ax.legend()
# 显示文字：同一只证券的两条时间序列共用坐标轴，一条是归于跳跃的每日方差，另一条是归于连续扩散的每日方差。
show_with_alt(
    fig,
    "Two series over time for one symbol: the daily variance attributed to jumps and the daily variance attributed to continuous diffusion, on the same axis.",
)

# %% [markdown]
# <a id="7-why-the-local-volatility-adjustment-matters"></a>
#
# ## 7. 为什么要采用局部波动率调整
#
# 朴素规则将满足 $|r_i / \hat\sigma_d| > 4$ 的柱线全部标记，其中 $\hat\sigma_d$ 是当日唯一的波动率水平。这忽略了日内波动率形态和市场状态的缓慢变化。相较于 Lee–Mykland，该方法在平静日过度检出（日度 $\hat\sigma_d$ 较小，略高于平常的柱线便超过固定的 $4\hat\sigma_d$ 阈值），在高波动日则容易漏检（要识别的剧烈变化本身抬高了日度 $\hat\sigma_d$，即使很大的柱线也可能无法超过 $4\hat\sigma_d$）。

# %%
daily_sigma = returns.group_by(["symbol", "date"]).agg(daily_std=pl.col("log_return").std())
naive = (
    returns.join(daily_sigma, on=["symbol", "date"])
    .with_columns(naive_z=pl.col("log_return") / pl.col("daily_std"))
    .with_columns(naive_jump=pl.col("naive_z").abs() > NAIVE_Z_THRESHOLD)
)
comparison = (
    flagged.join(naive.select("symbol", "timestamp", "naive_jump"), on=["symbol", "timestamp"])
    .group_by("symbol")
    .agg(
        lm_jumps=pl.col("is_jump").sum(),
        naive_jumps=pl.col("naive_jump").sum(),
        both=(pl.col("is_jump") & pl.col("naive_jump")).sum(),
        lm_only=(pl.col("is_jump") & ~pl.col("naive_jump")).sum(),
        naive_only=(~pl.col("is_jump") & pl.col("naive_jump")).sum(),
    )
    .sort("symbol")
)

# %% [markdown]
# 将每只证券的标记分成三类：两种规则都视作跳跃的柱线；仅 Lee–Mykland 标记的柱线（朴素规则的*漏检*，主要发生在高波动日，被推高的日度 $\hat\sigma_d$ 掩盖真实跳跃）；以及仅朴素规则标记的柱线（在平静日*过度触发*，较小的日度 $\hat\sigma_d$ 使普通柱线看似极端）。任一侧若有显著分歧，固定阈值规则就不能安全地替代局部检验。

# %%
syms = comparison["symbol"].to_list()
x = np.arange(len(syms))
w = 0.26
fig, ax = plt.subplots(figsize=(9, 4))
# 显示文字：两种方法一致
ax.bar(x - w, comparison["both"].to_numpy(), w, color=COLORS["blue"], label="Both agree")
# 显示文字：只有 Lee–Mykland 标记
ax.bar(x, comparison["lm_only"].to_numpy(), w, color=COLORS["amber"], label="Lee–Mykland only")
# 显示文字：只有朴素规则标记
ax.bar(x + w, comparison["naive_only"].to_numpy(), w, color=COLORS["copper"], label="Naive only")
ax.set_xticks(x)
ax.set_xticklabels(syms)
ax.set_xlabel("Symbol")
# 显示文字：已标记的柱线（根）
ax.set_ylabel("Flagged bars (count)")
# 显示文字：固定收益阈值与 Lee–Mykland 标记的柱线比较
ax.set_title("Bars flagged by a fixed return threshold against Lee-Mykland")
ax.legend()
# 显示文字：比较两种规则对跳跃柱线的判定：固定收益率阈值与 Lee–Mykland 检验在哪些柱线同时触发，又在哪些柱线上单独触发。
show_with_alt(
    fig,
    "A comparison of which bars two rules flag as jumps: a fixed return threshold and the Lee-Mykland test, showing where they agree and where each fires alone.",
)

# %% [markdown]
# <a id="8-materialize-the-jump-feature-panel"></a>
#
# ## 8. 生成跳跃特征面板
#
# 输出按证券、交易日组织的数据表，包含下游章节直接使用的特征：总跳跃数、带符号的跳跃方差、跳跃占总已实现方差的比例。可将它们与第 7–8 章的柱线级特征面板关联。

# %%
features = daily_jump_counts.select(
    "symbol",
    "date",
    "jump_count",
    "signed_jump_var",
    pl.col("jump_var").alias("jump_variance"),
    pl.col("jump_share_rv").alias("jump_share"),
    pl.col("rv").alias("rv_total"),
    pl.col("bv").alias("continuous_variance"),
).sort(["symbol", "date"])
features.write_parquet(OUTPUT_DIR / "daily_jump_features.parquet")
# 显示文字：已将 `{features.height:,}` 行写入 `{display_path(OUTPUT_DIR / 'daily_jump_features.parquet')}`
print(
    f"Wrote {features.height:,} rows to {display_path(OUTPUT_DIR / 'daily_jump_features.parquet')}"
)
features.head(10)

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点回顾
#
# - 已实现方差计入了跳跃，因此会高估扩散风险。双幂变差提供对跳跃稳健的连续方差估计，两者之差反映跳跃的贡献。
# - Lee–Mykland 检验能适应随时间变化的波动率，因此其结果可以跨波动状态比较，而固定阈值规则缺乏这种可比性。多重检验阈值仅在渐近意义上将族错误率控制在目标水平。采用十二根柱线的波动率窗口时，无跳跃时段中至少有一根柱线被标记的时段占比远高于 `JUMP_ALPHA`。第 3 节输出了每个无跳跃时段的平均标记数，解读实际跳跃计数前应先扣除这一基准。
# - 在可检验窗口内，按日内时刻统计的 Lee–Mykland 跳跃检出率在临近收盘时明显上升（每个时段最初的 `LEE_MYKLAND_K - 1` 根柱线无法直接检验）。各窗口的占比见 §5 的输出。本笔记本没有按是否有预定消息发布对交易日作条件分析。§6 的每日方差分解显示跳跃贡献呈间歇性，但该分析未与外部新闻日历对齐。
# - 上述日度特征可直接用于第 7 章（以跳跃为条件构造标签和按事件时间采样）及第 8 章（波动率状态特征和特征分层）。
