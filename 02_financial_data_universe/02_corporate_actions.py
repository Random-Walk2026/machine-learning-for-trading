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
# <a id="corporate-actions-adjusting-for-splits-and-dividends"></a>
#
# # 公司行为：历史股价的拆股与股息调整
#
# **Docker 镜像**：`ml4t`
#
# **目的**：说明为什么股票拆股或派发现金股息时，未经调整的价格序列会失真地反映收益率；推导行业通行的做法，即以最新价格为基准向历史回算（前复权，backward adjustment），并以 Quandl WIKI 提供的预复权序列为基准，验证 `ml4t.data.adjustments.apply_corporate_actions` 的实现。
#
# **学习目标**：
#
# - 识别拆股和股息如何破坏原始价格的连续性。
# - 运用拆股和股息的向后调整公式。
# - 使用 `apply_corporate_actions` 生成复权后的 OHLCV（开、高、低、收、成交量）面板。
# - 对照可靠的参考序列验证复权价格。
# - 根据策略的持有期限选择合适的价格口径。
#
# **对应书中章节**：§2.3“数据来源的尽职调查框架”和 §2.2“各资产类别的市场数据概览”。
#
# **前置条件**：本地磁盘上已有 Wiki Prices 美国股票 Parquet 数据（`load_us_equities` 通过 `ML4T_DATA_PATH` 查找），并已安装 `ml4t-data` 库。

# %%
# 中文说明
# 公司行为：调整历史价格序列中的拆股和股息影响。
"""Corporate Actions — Adjusting for splits and dividends in historical price series."""

import inspect
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from ml4t.data.adjustments import apply_corporate_actions

from data import load_us_equities
from utils.paths import get_chapter_dir
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 生产环境默认参数；在持续集成（CI）中由 Papermill 注入覆盖值。

# %% [markdown]
# <a id="1-why-corporate-actions-matter"></a>
#
# ## 1. 为什么要考虑公司行为
#
# 公司行为会打断价格序列的连续性。若不正确调整：
#
# - **拆股**看起来像股价暴跌（例如，2:1 拆股看起来产生了 $-50\%$ 的收益率）。
# - **股息**使价格在除息日下调，从而扭曲收益率计算。
# - 因此，根据未经调整的价格计算的**机器学习特征**会出现系统性错误。
#
# <a id="types-of-corporate-actions"></a>
#
# ### 公司行为的类型
#
# | 类型 | 说明 | 对价格的影响 | 对股数的影响 |
# |------|-------------|-----------------|------------------|
# | 拆股 | 例如 2:1 拆股 | 减半 | 加倍 |
# | 反向拆股（并股） | 例如 1:4 并股 | 变为原来的四倍 | 减至四分之一 |
# | 现金股息 | 向股东支付现金 | 下调股息金额 | 不变 |
# | 股票股利 | 增发股票 | 按比例下调 | 增加 |

# %% [markdown]
# <a id="2-load-the-wiki-prices-panel"></a>
#
# ## 2. 加载 Wiki Prices 面板
#
# Quandl WIKI 很适合研究公司行为。它同时提供原始价格、原始拆股与派息事件，以及预先算好的复权序列。因此，复权价格列还可以作为核对计算结果的参考。

# %%
raw_wiki = load_us_equities()
# 显示文字：已加载 Wiki Prices，共 `{len(raw_wiki):,}` 行。
print(f"Wiki Prices loaded: {len(raw_wiki):,} rows")

# %% [markdown]
# 苹果公司是一个很清楚的例子：其股价历史较长，经历过拆股和派息，而且每次拆股的幅度都足以在原始价格中一眼辨认。

# %%
dividend_col = "ex_dividend" if "ex_dividend" in raw_wiki.columns else "ex-dividend"
aapl = raw_wiki.filter(pl.col("symbol") == "AAPL").sort("timestamp")

n_splits = aapl.filter(pl.col("split_ratio") != 1.0).height
n_dividends = aapl.filter(pl.col(dividend_col) > 0).height
# 显示文字：AAPL 记录数：`{len(aapl):,}`（`{aapl['timestamp'].min()}` 至 `{aapl['timestamp'].max()}`）
print(f"AAPL records: {len(aapl):,}  ({aapl['timestamp'].min()} to {aapl['timestamp'].max()})")
# 显示文字：有记录的公司行为：`{n_splits}` 次拆股、`{n_dividends}` 次现金派息
print(f"Corporate actions on record: {n_splits} splits, {n_dividends} cash dividends")

# %% [markdown]
# 下面列出 AAPL 历史上的拆股。`close` 是当日实际交易的收盘价；`adj_close` 则是将此后发生的每一次拆股和派息都计入后，回算到当日的价格。调整以最后一个观测日为基准，两种价格在该日相等；往前追溯得越远，复权价格就越小。

# %%
splits = aapl.filter(pl.col("split_ratio") != 1.0)
splits.select(["timestamp", "close", "split_ratio", "adj_close"])

# %% [markdown]
# 值得逐步核算第一次拆股所在行，因为它能说明复权列是怎样构成的。把当日实际交易的收盘价除以此后所有拆股比例的乘积，结果就接近复权价格；剩下的差额来自此后的一连串股息。

# %%
first_split = splits.row(0, named=True)
later_splits = splits.filter(pl.col("timestamp") > first_split["timestamp"])["split_ratio"]
split_product = float(later_splits.product())
split_only = first_split["close"] / split_product

# 显示文字：`{first_split['timestamp']:%B %Y}` 的收盘价为 **\$`{first_split['close']:.2f}`**，除以后续 `{len(later_splits)}` 次拆股比例的乘积 **`{' x '.join((f'{r:.0f}' for r in later_splits))}` = `{split_product:.0f}`**，得到 **\$`{split_only:.2f}`**。这一行的复权收盘价为 **\$`{first_split['adj_close']:.2f}`**，差额来自苹果此后派发的历次股息。
display(
    Markdown(
        f"The {first_split['timestamp']:%B %Y} close of "
        f"**\\${first_split['close']:.2f}** divided by the "
        f"**{' x '.join(f'{r:.0f}' for r in later_splits)} = {split_product:.0f}** of the "
        f"{len(later_splits)} later splits is **\\${split_only:.2f}**. The adjusted close "
        f"on that row is **\\${first_split['adj_close']:.2f}**, and the difference is every "
        f"dividend Apple has paid since."
    )
)

# %% [markdown]
# 这里列出 54 次现金股息中的前十次。每笔股息金额均按其除息日当时的美元口径列示，因此不能直接与同一行的 `adj_close` 比较。

# %%
dividends = aapl.filter(pl.col(dividend_col) > 0)
dividends.select(["timestamp", "close", dividend_col, "adj_close"]).head(10)

# %% [markdown]
# <a id="3-three-ways-to-represent-prices"></a>
#
# ## 3. 表示价格的三种口径
#
# 1. **原始价格（不复权）**：交易所实际成交的价格。最适合模拟订单执行，但在公司行为发生日会扭曲收益率。
# 2. **仅作拆股调整**：只调整拆股。短线交易中若股息影响微不足道，可采用这种口径。
# 3. **总回报复权（拆股和股息均调整）**：机器学习特征、因子研究以及长期回测的标准口径。
#
# 选择哪种口径，决定了算出的收益率是否具有经济意义，还是主要反映了记账方式造成的假象。

# %% [markdown]
# <a id="4-raw-vs-adjusted-cumulative-return"></a>
#
# ## 4. 原始与复权收盘价计算的累计收益
#
# 分别以原始和复权收盘价计算累计收益，并用对数坐标绘图。每次拆股都会在原始价格序列中留下断点。

# %%
dates_arr = aapl["timestamp"].to_numpy()
raw_close = aapl["close"].to_numpy()
adj_close = aapl["adj_close"].to_numpy()
split_dates = splits["timestamp"].to_numpy()
split_ratios = splits["split_ratio"].to_numpy()

raw_returns = np.diff(raw_close) / raw_close[:-1]
adj_returns = np.diff(adj_close) / adj_close[:-1]
raw_cumret = np.cumprod(1 + raw_returns)
adj_cumret = np.cumprod(1 + adj_returns)

# %%
fig, ax = plt.subplots(figsize=(12, 6), layout="tight")
# 显示文字：复权价格（正确）
ax.plot(
    dates_arr[1:], adj_cumret, label="Adjusted prices (correct)", color=COLORS["blue"], linewidth=2
)
# 显示文字：原始价格（错误）
ax.plot(
    dates_arr[1:], raw_cumret, label="Raw prices (wrong)", color=COLORS["negative"], linewidth=2
)

for d, ratio in zip(split_dates, split_ratios, strict=False):
    ax.axvline(d, color="gray", linestyle="--", alpha=0.4, linewidth=1)
    idx = np.searchsorted(dates_arr[1:], d)
    if idx < len(adj_cumret):
        ax.annotate(
            f"{int(ratio)}:1 split",
            xy=(d, adj_cumret[idx]),
            xytext=(10, 20),
            textcoords="offset points",
            fontsize=9,
            color="gray",
            arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5),
        )

# 显示文字：按原始价格计算的累计收益：`{raw_cumret[-1]:.0f}` 倍
# 按复权价格计算的累计收益：`{adj_cumret[-1]:.0f}` 倍
# （后者是前者的 `{adj_cumret[-1] / raw_cumret[-1]:.0f}` 倍）
ax.annotate(
    f"Raw: {raw_cumret[-1]:.0f}x\nAdjusted: {adj_cumret[-1]:.0f}x\n({adj_cumret[-1] / raw_cumret[-1]:.0f}x difference)",
    xy=(dates_arr[-1], (raw_cumret[-1] + adj_cumret[-1]) / 2),
    xytext=(-120, 0),
    textcoords="offset points",
    fontsize=11,
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
    ha="right",
)
# 显示文字：在原始股价中，每次拆股都像一次暴跌，
# 使两条累计收益曲线逐渐分开。
ax.annotate(
    "Each split looks like a crash\nin raw prices, causing\ncumulative returns to diverge",
    xy=(split_dates[2], raw_cumret[np.searchsorted(dates_arr[1:], split_dates[2])]),
    xytext=(50, -30),
    textcoords="offset points",
    fontsize=9,
    style="italic",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="gray"),
    arrowprops=dict(arrowstyle="->", color="gray"),
)

# 显示文字：累计收益（起点 = 1）
ax.set_ylabel("Cumulative return (start = 1)")
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：在原始序列中，每次拆股都表现为暴跌，此后产生的差距始终没有弥合
ax.set_title("Every split reads as a crash in the raw series, and the gap never closes")
ax.legend(loc="upper left", fontsize=10)
ax.set_yscale("log")
ax.set_ylim(0.5, adj_cumret[-1] * 1.5)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}x" if x >= 1 else f"{x:.1f}x"))
ax.grid(True, alpha=0.3)
# 显示文字：两条曲线用对数坐标表示 1980 至 2018 年的累计收益。复权曲线稳步上升到起始值的数百倍；原始曲线在四个标出的拆股日均大幅向下跳变，终值远低于复权曲线。
show_with_alt(
    fig,
    "Two cumulative return curves on a log scale from 1980 to 2018. The adjusted curve rises "
    "steadily to several hundred times its starting value; the raw curve steps down sharply "
    "at each of the four marked split dates and ends far below it.",
)

# %% [markdown]
# <a id="figure-23-inputs"></a>
#
# ### 图 2.3 的输入数据
#
# 印刷版的图 2.3 在图书仓库中根据下方写出的两个数据框绘制。这样，构建图书时会直接绘制本笔记本算出的曲线，无须重新计算复权。

# %%
ARTIFACTS_DIR = get_chapter_dir(2) / "output" / "book_figure_artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
pl.DataFrame(
    {
        "timestamp": dates_arr[1:],
        "adj_cumret": adj_cumret,
        "raw_cumret": raw_cumret,
    }
).write_parquet(ARTIFACTS_DIR / "figure_2_3_corporate_actions_curves.parquet")
pl.DataFrame(
    {
        "split_date": split_dates,
        "split_ratio": split_ratios,
    }
).write_parquet(ARTIFACTS_DIR / "figure_2_3_corporate_actions_splits.parquet")
# 显示文字：已为书中的图写出 `{len(adj_cumret):,}` 个日期和 `{len(split_dates)}` 次拆股
print(f"Wrote {len(adj_cumret):,} dates and {len(split_dates)} splits for the book figure")

# %% [markdown]
# 值得关注的是差距有多大。原始序列漏掉了全部股息，也漏掉了每次拆股改变持股数量的影响。持有期足够长时，这并非只需稍加修正的小误差：它占了收益的大部分。

# %%
# 显示文字：期末累计收益（原始价格）：`{raw_cumret[-1]:.1f}` 倍
print(f"Final cumulative return — raw prices:      {raw_cumret[-1]:.1f}x")
# 显示文字：期末累计收益（复权价格）：`{adj_cumret[-1]:.1f}` 倍
print(f"Final cumulative return — adjusted prices: {adj_cumret[-1]:.1f}x")
# 显示文字：比值：按复权价格计算的期末累计收益是按原始价格计算的 `{adj_cumret[-1] / raw_cumret[-1]:.0f}` 倍
print(f"Ratio: {adj_cumret[-1] / raw_cumret[-1]:.0f}x difference")
# 显示文字：原始价格将累计收益低估了 `{(adj_cumret[-1] / raw_cumret[-1] - 1) * 100:.0f}`%
print(
    f"Raw prices understate the cumulative return by {(adj_cumret[-1] / raw_cumret[-1] - 1) * 100:.0f}%"
)

# %% [markdown]
# <a id="5-the-apply_corporate_actions-api"></a>
#
# ## 5. `apply_corporate_actions` 接口
#
# `ml4t.data.adjustments` 中的 `apply_corporate_actions` 函数实现了 Quandl 及多数主要数据供应商所用的向后调整方法。从函数签名可以看出它对输入口径的约定。

# %%
print(f"apply_corporate_actions{inspect.signature(apply_corporate_actions)}")

# %% [markdown]
# 现在对 AAPL 作复权调整。函数要求有 `date` 列，返回的数据框保留输入列并新增 `adj_*` 列。调用时先从本项目的标准 `timestamp` 模式转换，返回后再转回。

# %%
adjusted = apply_corporate_actions(
    aapl.rename({"timestamp": "date"}),
    split_col="split_ratio",
    dividend_col=dividend_col,
    price_cols=["open", "high", "low", "close"],
    volume_col="volume",
).rename({"date": "timestamp"})

# 显示文字：复权后新增的列：
print("Adjusted columns:", [c for c in adjusted.columns if c.startswith("adj_")])

# %% [markdown]
# 并排列出首次公开发行日、三个拆股日和数据集结束日的结果。`our_adj_close` 是本笔记本调用 `apply_corporate_actions` 得出的复权收盘价；`quandl_adj_close` 是数据集随附的预计算复权序列。

# %%
example_dates = [
    date(1980, 12, 12),
    date(1987, 6, 16),
    date(2000, 6, 21),
    date(2014, 6, 9),
    date(2018, 3, 27),
]

comparison = (
    adjusted.filter(pl.col("timestamp").is_in(example_dates))
    .select(
        pl.col("timestamp"),
        pl.col("close").alias("raw_close"),
        pl.col("adj_close").alias("our_adj_close"),
        pl.col("split_ratio"),
    )
    .join(
        aapl.select(
            pl.col("timestamp"),
            pl.col("adj_close").alias("quandl_adj_close"),
        ),
        on="timestamp",
    )
    .sort("timestamp")
)

comparison

# %% [markdown]
# <a id="6-validation-against-quandls-reference"></a>
#
# ## 6. 对照 Quandl 的参考序列进行验证
#
# 逐行比较本地计算的复权收盘价与 Quandl 预先计算的数值。
#
# 做比较需要设置容差。容差的依据决定了这项比较有无实际意义。复权是递推计算：从后往前，每个交易日做一次乘法。每次乘法都可能损失双精度浮点数最低一位的精度，所以即使两种实现采用完全相同的方法，两个序列最多仍可能相差约“步数 × 机器精度（machine epsilon）”。下面就用这个乘积建立界限，超过它的差异意味着算法口径不同，不能归因于浮点运算。
#
# 如果只为取一个整齐的数而指定容差，例如用千分之一，就会比上述界限宽松许多个数量级。即使某个实现与 Quandl 对股息的处理约定完全不同，也可能通过检验。

# %%
our_adj = adjusted["adj_close"].to_numpy()
quandl_adj = aapl["adj_close"].to_numpy()
dates = adjusted["timestamp"].to_numpy()

absolute_diff = np.abs(our_adj - quandl_adj)
relative_diff = absolute_diff / quandl_adj

# 每行执行一次乘法，每次都可能损失最低一位的精度。再把界限乘以一百，让检验关注计算方法本身，而不受编译器改变求值顺序的影响。
accumulation_bound = 100 * len(our_adj) * float(np.finfo(np.float64).eps)

# 显示文字：比较的总行数：`{len(our_adj):,}`
print(f"Total comparisons:          {len(our_adj):,}")
# 显示文字：最大绝对差额：$`{absolute_diff.max():.2e}`
print(f"Max absolute difference:    ${absolute_diff.max():.2e}")
# 显示文字：最大相对差异：`{relative_diff.max():.2e}`
print(f"Max relative difference:    {relative_diff.max():.2e}")
# 显示文字：相对差异中位数：`{np.median(relative_diff):.2e}`
print(f"Median relative difference: {np.median(relative_diff):.2e}")
# 显示文字：累积舍入误差界限：`{accumulation_bound:.2e}`
print(f"Accumulation bound:         {accumulation_bound:.2e}")
print()
if relative_diff.max() <= accumulation_bound:
    # 显示文字：验证通过：两个序列的差异均可由累积舍入误差解释。
    print("VALIDATION PASSED - the two series differ only by accumulated rounding.")
else:
    n_out = int((relative_diff > accumulation_bound).sum())
    # 显示文字：验证失败：有 `{n_out}` 行的差异超出舍入误差可以解释的幅度。
    print(f"VALIDATION FAILED - {n_out} rows differ by more than rounding can explain.")

# %% [markdown]
# 图形核查：在对数价格图上，两条复权价格曲线重合；滚动计算的相对差异始终低于容差线。

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8), layout="tight")

ax1 = axes[0]
# 显示文字：本地计算的复权价格
ax1.plot(dates, our_adj, label="Our adjustment", alpha=0.85)
# 显示文字：Quandl 的复权价格
ax1.plot(dates, quandl_adj, label="Quandl adjustment", alpha=0.85, linestyle="--")
# 显示文字：复权价格（$）
ax1.set_ylabel("Adjusted price ($)")
# 显示文字：在肉眼能够分辨的精度范围内，两种复权结果始终一致
ax1.set_title("The two adjustments agree everywhere the eye can separate them")
ax1.set_yscale("log")
ax1.legend()

ax2 = axes[1]
ax2.plot(dates, relative_diff, color=COLORS["blue"], linewidth=1.2, alpha=0.9)
# 显示文字：累积舍入误差界限
ax2.axhline(
    accumulation_bound,
    color=COLORS["negative"],
    linestyle="--",
    linewidth=1.5,
    label="Accumulated-rounding bound",
)
ax2.set_yscale("log")
# 显示文字：相对差异
ax2.set_ylabel("Relative difference")
# 显示文字：日期
ax2.set_xlabel("Date")
# 显示文字：剩余差异来自浮点运算的误差累积，两者的计算方法一致
ax2.set_title("What is left is floating-point drift, not a difference in method")
ax2.set_ylim(relative_diff[relative_diff > 0].min() / 2, accumulation_bound * 2)
ax2.legend()

# 显示文字：上图以对数坐标绘制两条复权价格序列，在整个历史区间内它们都重合。下图是二者的百分比相对差异，各年的差异都远低于表示容差的虚线。
show_with_alt(
    fig,
    "Above, two adjusted price series on a log scale that lie on top of each other over the "
    "whole history. Below, their relative difference in percent, which stays well under the "
    "dashed tolerance line across every year.",
)

# %% [markdown]
# <a id="7-the-adjustment-formulas"></a>
#
# ## 7. 复权公式
#
# 行业通行的方法是**从最新价格往回调整**：从最近日期的 `factor = 1` 出发沿时间向前回溯，每遇到一项公司行为就把因子乘以相应的调整倍数。这样，事件之后的价格保持不变，更早的历史价格按比例调低。
#
# **拆股调整。** 若拆股比例为 $R$，则在拆股前一日，须将此前的所有价格除以 $R$：
#
# $$\text{factor}_{t-1} = \text{factor}_{t} \times \frac{1}{R_t}.$$
#
# **股息调整。** 设除息日为 $t$，前一日收盘价为 $P_{t-1}$，股息金额为 $D_t$，则除息日前各日价格的调整倍数为
#
# $$m_t = \frac{P_{t-1} - D_t}{P_{t-1}} = 1 - \frac{D_t}{P_{t-1}}, \qquad
#   \text{factor}_{t-1} = \text{factor}_{t} \times m_t.$$
#
# **合并计算。** 任一日期 $d$ 的复权价格为
#
# $$P^{\text{adj}}_d = P^{\text{raw}}_d \cdot \text{factor}_d.$$
#
# 按这条规则向前回算，可以保证复权序列算出的收益率等于持有股票并将股息再投资所获得的总回报率。

# %% [markdown]
# <a id="numeric-demonstration--split"></a>
#
# ### 数值示例：拆股


# %%
def demonstrate_split_adjustment(
    price_before: float = 270.0, shares_before: int = 100, ratio: float = 3.0
) -> None:
    # 中文说明
    # 打印拆股时向前回算历史价格的完整示例。
    """Print a worked example of backward split adjustment."""
    value_before = price_before * shares_before
    price_after = price_before / ratio
    shares_after = shares_before * ratio
    value_after = price_after * shares_after

    # 显示文字：`{int(ratio)}`:1 拆股前：股价 $`{price_before:.2f}`，持股数 `{shares_before:d}`，持仓价值 $`{value_before:,.2f}`
    print(
        f"Before {int(ratio)}:1 split — price ${price_before:.2f}, shares {shares_before:d}, value ${value_before:,.2f}"
    )
    # 显示文字：`{int(ratio)}`:1 拆股后：股价 $`{price_after:.2f}`，持股数 `{int(shares_after):d}`，持仓价值 $`{value_after:,.2f}`
    print(
        f"After  {int(ratio)}:1 split — price ${price_after:.2f}, shares {int(shares_after):d}, value ${value_after:,.2f}"
    )
    # 显示文字：往回调整后的历史股价：$`{price_before:.2f}` / `{ratio:.0f}` = $`{price_before / ratio:.2f}`
    print(
        f"Backward-adjusted historical price: ${price_before:.2f} / {ratio:.0f} = ${price_before / ratio:.2f}"
    )
    # 显示文字：复权后的序列现在连续：$`{price_before / ratio:.2f}` -> $`{price_after:.2f}`
    print(f"Adjusted series is now continuous: ${price_before / ratio:.2f} -> ${price_after:.2f}")


# %%
demonstrate_split_adjustment()

# %% [markdown]
# <a id="numeric-demonstration--dividend"></a>
#
# ### 数值示例：股息


# %%
def demonstrate_dividend_adjustment(price_before_ex: float = 100.0, dividend: float = 5.0) -> None:
    # 中文说明
    # 打印按股息向前回算历史价格的完整示例。
    """Print a worked example of backward dividend adjustment."""
    price_on_ex = price_before_ex - dividend
    raw_return = (price_on_ex - price_before_ex) / price_before_ex
    multiplier = price_on_ex / price_before_ex
    adjusted_before = price_before_ex * multiplier
    adj_return = (price_on_ex - adjusted_before) / adjusted_before

    # 显示文字：除息前一日：$`{price_before_ex:.2f}`　股息：$`{dividend:.2f}`　除息日：$`{price_on_ex:.2f}`
    print(
        f"Day before ex: ${price_before_ex:.2f}    Dividend: ${dividend:.2f}    Ex-date: ${price_on_ex:.2f}"
    )
    # 显示文字：除息日的未复权收益率：`{raw_return:.1%}`
    print(f"Raw return on ex-date:      {raw_return:.1%}")
    # 显示文字：向前回算的调整倍数：`{price_on_ex:.2f}` / `{price_before_ex:.2f}` = `{multiplier:.4f}`
    print(f"Backward multiplier: {price_on_ex:.2f} / {price_before_ex:.2f} = {multiplier:.4f}")
    # 显示文字：复权后的除息前股价：$`{price_before_ex:.2f}` × `{multiplier:.4f}` = $`{adjusted_before:.2f}`
    print(
        f"Adjusted pre-ex price: ${price_before_ex:.2f} × {multiplier:.4f} = ${adjusted_before:.2f}"
    )
    # 显示文字：除息日的复权收益率：`{adj_return:.1%}`
    print(f"Adjusted return on ex-date: {adj_return:.1%}")


# %%
demonstrate_dividend_adjustment()

# %% [markdown]
# 这一约定按以下方式处理股息：假设投资者以除息前一日的收盘价将股息再投资于该股票。真实市场上，除息日的价格变动不一定恰好等于股息；这种调整是为了构造连续总回报序列而采用的*约定*，不能将它理解为对实际价格行为的描述。

# %% [markdown]
# <a id="8-practical-implications-for-ml-trading"></a>
#
# ## 8. 在机器学习交易中的实际应用
#
# | 用途 | 价格口径 | 原因 |
# |-------------------------------|---------------------------|--------|
# | 特征工程 | 总回报复权 | 收益率必须具有经济意义 |
# | 长期回测 | 总回报复权 | 纳入历次股息并处理拆股引起的价格跳变 |
# | 订单执行模拟 | 原始价格 | 与交易所的实际成交价一致 |
# | 日内交易（< 1 天） | 仅作拆股调整 | 在高频交易尺度上股息影响可忽略 |
# | 因子研究 | 总回报复权 | 学术文献采用的标准口径 |

# %% [markdown]
# <a id="worked-example--dividend-impact-on-momentum"></a>
#
# ### 实例：股息对动量的影响
#
# 一个用五只 ETF 构成的轮动动量子组合，可以说明：当股息率差异较大时，只看价格的动量可能把不同资产的相对顺序排错。以下数字构成简化的单期示例，并非实际测得的收益率。

# %%
universe = pl.DataFrame(
    {
        "symbol": ["SPY", "QQQ", "TLT", "GLD", "EFA"],
        "price_return": [0.10, 0.15, -0.02, 0.08, 0.07],
        "dividend_yield": [0.015, 0.005, 0.025, 0.00, 0.025],
    }
).with_columns(total_return=pl.col("price_return") + pl.col("dividend_yield"))

ranked = universe.with_columns(
    rank_price=pl.col("price_return").rank(descending=True, method="ordinal"),
    rank_total=pl.col("total_return").rank(descending=True, method="ordinal"),
).with_columns(
    # 相减前先转换为有符号数据类型。排名原本是 u32 无符号整数，名次下降（如 GLD 从第 3 名降至第 4 名）时，直接相减会向下溢出为一个极大的数。
    rank_change=pl.col("rank_price").cast(pl.Int32) - pl.col("rank_total").cast(pl.Int32)
)

ranked.select(
    [
        "symbol",
        "price_return",
        "dividend_yield",
        "total_return",
        "rank_price",
        "rank_total",
        "rank_change",
    ]
)

# %% [markdown]
# 在这五只 ETF 中，计入股息会改变排名：EFA 上升一位，GLD 下降一位。TLT 从负的价格收益变成微弱的正总回报，但仍排最后。只看价格的动量信号会漏掉这些名次变化；数年内反复决策，其影响会逐次累积。

# %% [markdown]
# <a id="9-data-source-conventions"></a>
#
# ## 9. 各数据来源的复权约定
#
# 不同供应商采用的复权约定有所不同。下表概括最常见的情况。在判断供应商的 `close` 列究竟保存哪种价格之前，务必先用一个已知的拆股日或除息日加以核实。
#
# | 供应商 | “Close”列 | “Adj Close”列 |
# |--------------------|-----------------------|------------------------|
# | Quandl WIKI | 完全未经调整 | 同时调整拆股与股息 |
# | Yahoo Finance | 可能已经过拆股调整 | 同时调整拆股与股息 |
# | Bloomberg | 未调整 | 可配置 |
# | Binance（加密资产） | 未调整 | 不适用（无拆股） |
#
# Yahoo Finance 尤其需要注意：网页界面、`yfinance` 库与 REST API 的行为会有差别。接入新来源时，稳妥做法是调取一个已知拆股日的数据。对 AAPL，标准测试案例是 2014-06-09（7:1 拆股）；检查拆股前的价格是否已经除以拆股比例。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **公司行为与投资收益是两回事，单凭原始价格序列无法区分两者。** 用未经复权的收盘价计算收益率，每次拆股都会被计作一笔由拆股比例决定的亏损。持有期一长，这些假象便会主导策略原本要衡量的结果。
# - **回溯复权以当前价格为基准。** 最近一个交易日的调整因子取 1，再逐日向过去回算。今天的价格保持原值，历史价格则按比例调整到同一口径。因此，几十年前的复权价格并非当时任何人实际支付的价格。供应商一旦修订某个历史时点的数据，该时点之前的每个复权值都会随之改变。
# - **使用复权结果前，先对照参考序列验证。** 本面板同时提供原始价格和预先计算的复权序列，可以逐行核对本地实现的结果。如果数据源没有附带参考序列，检查一个已知拆股日就足以判断供应商的 `close` 列采用哪种口径。
# - **容差反映对累计误差的判断，不能单独证明结果正确。** 此处每个交易日递推一次，两个序列会因浮点误差而略有偏离，偏差随历史区间延长而增大。应根据这种误差累积机制设定容差，并说明依据。随意选定一个容差就宣布通过，起不到检验作用。
# - **根据决策选择价格口径。** 收益率和特征取自总回报序列，成交价取自原始价格序列。只有当持有期短到足以忽略股息影响时，这一区别才不再重要。判断依据是持有期限，而非数据本身。
#
# **已知局限。** 复权采用一种计算约定，假设股息按除息前一日的收盘价再投资。真实市场上，除息日的价格变动与股息金额并不完全相等。这里只验证了一个标的，整个面板并未全部通过检验。`15_survivorship_bias_detection` 会找出检验失败之处。动量示例是用预设数值构造的简化单期示例，并非实测结果。
#
# **下一篇**：`03_etfs_eda` 分析轮动策略使用的 ETF 投资范围。
# **对应书中章节**：§2.3 和 §2.2。
