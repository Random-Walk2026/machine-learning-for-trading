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
# <a id="etfs-label-engineering"></a>
#
# # ETF：标签工程
#
# 本案例中的每个模型都要学习预测标签。即使标签出错，这里也不会发出警告，其后所有结果却都会跟着改变。因此，本笔记本先定义并核查标签，再设定特征必须超过的基准，最后写出标签文件，供案例后续各阶段训练和评分使用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用公式写出远期收益标签，明确从哪个时点的哪种价格算到哪个时点的哪种价格。
# - 检查每一行有标签的观测，确认完整的远期窗口始终位于同一只 ETF 的序列内。
# - 衡量重叠标签携带多少独立信息。按每个标签最终兑现的日期切分诊断样本，以免触及留出集；只看观测日期不够。
# - 在日后用于给特征打分的同一批行上，衡量一个未经特征工程处理的信号相对标签的表现，让后续工作有一个事先确定的基准。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、准备工作与产物
#
# 对应第 7 章第 7.2 节。通过 `load_etfs()` 读取经过拆股和股息复权的日线（已在 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 中验证），并读取声明标签集合、期限和留出期边界的 `config/setup.yaml`。写出 `labels/fwd_ret_21d.parquet` 和 `labels/fwd_ret_5d.parquet`。最先打开它们的是 [`05_evaluation`](05_evaluation.ipynb)，它用主标签给经过工程处理的特征打分。从 `06_linear.py` 开始，各模型笔记本会读取各自训练所用的标签，并按照对应文件自身的时间线划分交叉验证折。

# %%
# 中文说明
# ETF：标签工程。
"""ETFs: Label Engineering."""

import math
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_etfs
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("etfs")
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# `MAX_SYMBOLS` 和 `START_DATE` 可缩小投资范围并缩短历史，供短时运行使用；这里两个参数均未设置。`MIN_SYMBOLS_FOR_DISPERSION` 规定了 E 节计算标准差所需的最小横截面规模。

# %% tags=["parameters"]
MAX_SYMBOLS = None
START_DATE = None
MIN_SYMBOLS_FOR_DISPERSION = 10

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的全部取值都来自 `config/setup.yaml`，包括标签集合、期限及留出期边界。如果案例明确声明了 `labels.horizons`，`resolve_label_horizon` 就读取该值，否则采用交叉验证缓冲长度。本例中两者相同。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
HORIZONS = {n: int(resolve_label_horizon("etfs", n, setup).rstrip("Dd")) for n in LABEL_NAMES}
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
VARIANT_LABEL = LABEL_NAMES[1]

# 显示文字：主标签 `{PRIMARY_LABEL}` 是未来 `{PRIMARY_HORIZON}` 个交易日的收益，对应月度持有期，也是这里每个模型的训练期限。变体 `{VARIANT_LABEL}` 采用同样的构造，期限改为 `{HORIZONS[VARIANT_LABEL]}` 个交易日，对应按周持有。自 `{HOLDOUT_START}` 起的数据全部留给最终测试。一行数据只有在其远期窗口于该日期之前结束时才属于开发期，仅仅在该日期之前被观测到还不够。
print(
    f"The primary label {PRIMARY_LABEL} is a forward return over {PRIMARY_HORIZON} trading "
    "sessions - the horizon a monthly hold spans, and the one every model here is trained on."
    f"\nThe variant {VARIANT_LABEL} is the same construction over {HORIZONS[VARIANT_LABEL]} "
    "sessions, which is what a weekly hold would need."
    f"\nEverything from {HOLDOUT_START} onward is left for the final test. A row belongs to the "
    "development window only when its forward window closes before that date, not merely when "
    "it is observed before it."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 这里检验的是横截面假设：在一个固定的流动性 ETF 集合中，过去两个季度上涨的 ETF，在随后一个月继续跑赢那些没有上涨的 ETF。标签本身是每只 ETF 在月度持有窗口内的自身远期收益；相对性的来源是评判方式，即比较同一天有报价的 ETF 之间的排名相关，而非某一只的绝对收益水平。`setup.yaml` 规定在月末收盘时决策、下一个开盘时执行，因此主标签期限确定为一个交易月。周度变体用来问同一假设能否在更短的持有期带来回报，这涉及换手和成本。
#
# 每个交易日都采样标签，不局限于月末。行数由此增加约一个数量级，相邻行也发生重叠。F 节将衡量这些行实际携带多少独立信息。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构造标签前的准备
#
# 只有价格序列经过复权、按序排列且完整，远期窗口才有意义。先按 `symbol`、再按 `timestamp` 排序，移位操作才会指向“这只 ETF 的下一个交易日”。
#
# 我们在完整价格历史上构造标签，随后才应用 `eligibility.csv` 中的资格规则，分别用于 G 节的基准和 `03_financial_features` 中可用于训练的面板。这个顺序确保期限以交易日计量：移位 $h$ 会在传入的数据框中数 $h$ 行，因此必须用仍包含每个交易日的那张表执行。
#
# 从 E 节开始，需要注意面板不平衡：有几只 ETF 在历史序列开始后才上市，因此某日有报价的证券数不等于整个投资范围的规模。下面所有横截面量，包括同日的离散程度和秩相关，都按当天实际有报价的 ETF 计算，而且必须达到一定数量才有解释意义。
#
# 下方输出的*摘要值*是构造标签所用价格数据的哈希值，根据本单元读取的证券代码、时间戳和收盘价三列计算。H 节将其与每份标签文件保存在一起，便于追溯该标签来自哪一次下载。

# %%
prices = load_etfs().select(["symbol", "timestamp", "close"]).sort(["symbol", "timestamp"])

if START_DATE is not None:
    prices = prices.filter(pl.col("timestamp") >= date.fromisoformat(START_DATE))
if MAX_SYMBOLS is not None:
    prices = prices.filter(
        pl.col("symbol").is_in(sorted(prices["symbol"].unique().to_list())[:MAX_SYMBOLS])
    )

MARKET_DATA_DIGEST = value_digest(prices, ["symbol", "timestamp", "close"])

per_session = prices.group_by("timestamp").len().sort("timestamp")

# 显示文字：`{prices['symbol'].n_unique()}` 只 ETF，`{len(prices):,}` 行，交易日期为 `{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`。
# 首日有 `{per_session['len'].item(0)}` 只报价，末日有 `{per_session['len'].item(-1)}` 只报价，横截面随时间逐渐充实。
# market_data 摘要值：`{MARKET_DATA_DIGEST}`
print(
    f"{prices['symbol'].n_unique()} ETFs, {len(prices):,} rows, sessions "
    f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
    f"\n{per_session['len'].item(0)} of them quote on the first session and "
    f"{per_session['len'].item(-1)} on the last, so the cross-section fills in over the history"
    f"\nmarket_data digest: {MARKET_DATA_DIGEST}"
)

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 构造标签
#
# 两个期限采用同一种执行约定，统一写为：
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+h}}{P_{i,t}} - 1$$
#
# 其中 $P$ 是复权收盘价，$t+h$ 对证券 $i$ 计数 $h$ 个**交易日**。这就是第 7.2 节的收盘到收盘约定。两个标签分别写到 `fwd_ret_21d` 和 `fwd_ret_5d` 列，使用相同的起点，只有 $h$ 不同。
#
# 在删除任何行之前，还要在完整价格序列上给两个辅助列编号。`from_end` 从每只证券的最后一个交易日向前倒数，供 D 节使用；`session` 则按时间向前给行情柱编号，供 F 节使用。这两列均不会写入标签的 parquet 文件。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    # 中文说明
    # 对每只证券计算 `horizon` 个交易日的收盘到收盘远期收益。
    """Close-to-close forward return over `horizon` trading sessions, per symbol."""
    return df.with_columns(
        (pl.col("close").shift(-horizon).over("symbol") / pl.col("close") - 1).alias(name)
    )


labels_df = prices.with_columns(
    (pl.len().over("symbol") - 1 - pl.int_range(pl.len()).over("symbol")).alias("from_end"),
    pl.int_range(pl.len()).over("symbol").alias("session"),
)
for label_name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, label_name)

print(f"Constructed {', '.join(LABEL_NAMES)}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总能给出某种结果，问题在于它是不是标签声称表示的那个量。下面四条性质必须成立，违反其中任何一条都不一定会报错，所以下面的单元使用 `assert` 逐项核查：
#
# 1. 如果一行的远期窗口不完整，标签就必须为空，不能填写数值。
# 2. 有标签的窗口不能跨过数据缺口。容差有推导依据：每周五个交易日时，$h$ 个交易日约合 $7h/5$ 个日历日，再给交易所假期留出一周。
# 3. 标签不能从一只证券跨到下一只。有标签行数等于行情柱总数减去每只证券的 $h$ 行；只有每个窗口都在其起始证券内结束，这个等式才成立。
# 4. 离散标签不能从空收益推导出来。这里两个标签都是连续值，因此检查它们的数据类型。
#
# 第 2 条按日历日测量窗口，因此能发现一周及以上的缺口，却无法识别缺失的单个交易日。要精确计算交易日数，需要交易所日历。

# %%
for label_name, horizon in HORIZONS.items():
    tol = math.ceil(horizon * 7 / 5) + 7
    # 针对第 2 条，计算远期窗口实际跨过的日历日数。
    spanned = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over("symbol") - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = spanned.filter(pl.col("from_end") < horizon)
    labelled = spanned.drop_nulls(label_name)

    # 1.
    assert tail[label_name].null_count() == tail.height, f"{label_name}: valued incomplete window"
    # 2.
    assert labelled.filter(pl.col("_span") > tol).height == 0, f"{label_name}: window gap"
    # 3.
    assert labelled.height == len(prices) - horizon * prices["symbol"].n_unique(), (
        f"{label_name}: label crosses a symbol boundary"
    )
    # 4.
    assert labels_df.schema[label_name] == pl.Float64, f"{label_name}: unexpected dtype"

    spans = labelled["_span"]
    # 显示文字：`{label_name}`：`{labelled.height:,}` 行有标签，跨度 `{spans.min()}`–`{spans.max()}` 天，容差为 `{tol}` 天，尾部有 `{tail.height:,}` 行为空。
    print(
        f"{label_name}: {labelled.height:,} labelled rows, spans {spans.min()}-{spans.max()}d "
        f"against a {tol}d tolerance, {tail.height:,} tail rows null"
    )

# %% [markdown]
# 断言失败会终止运行，但它们没有展示各标签究竟*在哪里*结束。下图给出了位置。位置零表示每只证券的最后一个交易日，恰好在尾部最后 `horizon` 个位置上，有标签证券所占比例降至零；在此之前，该比例始终为一。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(n).is_not_null().mean().alias(n) for n in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for label_name, color in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"]), strict=True):
    ax.step(
        profile["from_end"],
        profile[label_name],
        where="mid",
        color=color,
        linewidth=2,
        label=f"{label_name} (h={HORIZONS[label_name]})",
    )
# 显示文字：距每只证券序列末尾的交易日数
ax.set_xlabel("Sessions from the end of each symbol's series")
# 显示文字：标签非空的证券占比
ax.set_ylabel("Share of symbols with a non-null label")
ax.set_ylim(-0.05, 1.08)
# 显示文字：每个标签在尾部置空的交易日数恰好等于其期限
# 显示文字：位置 0 为每只证券的最后一个交易日，因此时间从右向左推进
add_message_title(
    ax,
    "Each label goes null over exactly its own horizon of tail sessions",
    subtitle="Position 0 is each symbol's last session, so time runs right to left",
)
ax.legend(loc="center left", frameon=False)
# 显示文字：两条阶梯曲线的横轴是从各证券序列末尾倒数的交易日。尾部的非空标签证券占比为零；5 个交易日标签在位置 5 跳到一，21 个交易日标签在位置 21 跳到一，所以每个标签在尾部缺失的交易日数恰好等于它自己的期限。
show_with_alt(
    fig,
    "Two step curves against sessions counted back from the end of each symbol's series. The "
    "share of symbols carrying a non-null label is zero at the tail and jumps to one at "
    "position 5 for the 5-session label and at position 21 for the 21-session label, so each "
    "goes null over exactly as many tail sessions as its own horizon.",
)

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基础发生率
#
# 标签的数值尺度如何？它随时间是否足够稳定，使模型在一个市场状态下拟合、在另一个状态下测到的仍是同一个量？从这里到 G 节，所有计算均只用**开发窗口**。划分依据是标签结果最终确定的日期，而不是观测该标签的日期。留出期开始前一周观测到的一行，其远期窗口可能在留出期内才结束，因此属于留出集；如果按观测日期过滤，这行就会混进开发集。标签文件本身保留所有行，只有诊断受到这个限制。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    # 显示文字：`{label_name}`：共有 `{frame.height:,}` 行开发样本，最晚观测日期为 `{frame['timestamp'].max()}`。
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 两个标签绘制在同一坐标轴上并采用相同的分箱，可以直接比较形状。注意观察：$h$ 个交易日标签的宽度应约为单日标签的 $\sqrt{h}$ 倍。图例给出各自的标准差。

# %%
bins = np.linspace(-0.20, 0.20, 61)
std = {n: dev[n][n].std() for n in LABEL_NAMES}
ratio = std[PRIMARY_LABEL] / std[VARIANT_LABEL]
theory = math.sqrt(PRIMARY_HORIZON / HORIZONS[VARIANT_LABEL])

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fills = {VARIANT_LABEL: dict(color=COLORS["amber"], alpha=0.55)}
fills[PRIMARY_LABEL] = dict(color=COLORS["blue"], histtype="step", linewidth=2)
for label_name in (VARIANT_LABEL, PRIMARY_LABEL):
    ax.hist(
        dev[label_name][label_name].to_numpy(),
        bins=bins,
        density=True,
        label=f"{label_name} (std {std[label_name]:.3f})",
        **fills[label_name],
    )
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
# 显示文字：远期收益；分箱覆盖 -20% 至 +20%，少数尾部观测落在范围之外
ax.set_xlabel("Forward return; the bins span -20% to +20% and a thin tail falls outside")
# 显示文字：密度
ax.set_ylabel("Density")
# 显示文字：两个标签的尺度均随期限的平方根变化
# 显示文字：开发窗口内采用相同分箱；各标签的标准差见图例
add_message_title(
    ax,
    "Both labels scale with the square root of their horizon",
    subtitle="Identical bins, development window; each label's standard deviation is in the legend",
)
ax.legend(loc="upper left", frameon=False)
# 显示文字：两个远期收益分布采用相同分箱，均以零为中心。5 个交易日标签对应较高较窄的填充直方图，密度峰值约为 26；21 个交易日标签对应较矮、宽得多的轮廓，峰值约为 13，在正负 0.15 附近仍可见。
show_with_alt(
    fig,
    "Two forward-return distributions on identical bins, centred on zero. The 5-session label "
    "is a tall narrow filled histogram peaking near density 26, and the 21-session label a "
    "lower, much wider outline peaking near 13 and still visible at plus and minus 0.15.",
)

# %% [markdown]
# 第二个稳定性问题关乎模型做排序时面对的横截面差异。横截面模型以同一日期内对证券排序的准确度评分，因此排序能获得多少收益，取决于当天各证券的收益相隔多远：在相同的信息系数下，离散程度加倍，收益也加倍。
#
# 我们先在每个日期内跨证券测量离散程度，再在每年内对这些日度结果取平均。

# %%
daily_dispersion = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"), pl.len().alias("n_symbols"))
    .filter(pl.col("n_symbols") >= MIN_SYMBOLS_FOR_DISPERSION)
)
annual = (
    daily_dispersion.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean().alias("dispersion"))
    .sort("year")
)
peak = annual.sort("dispersion", descending=True).row(0, named=True)
median_disp = annual["dispersion"].median()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.7)
# 显示文字：年度值的中位数
ax.axhline(median_disp, color=COLORS["copper"], linestyle="--", linewidth=1.2, label="median year")
ax.set_xticks(annual["year"].to_list()[::2])  # 使用整数年份，避免坐标轴显示小数
# 显示文字：年份
ax.set_xlabel("Year")
# 显示文字：日度横截面标准差的均值
ax.set_ylabel("Mean daily cross-sectional std")
# 显示文字：横截面离散程度远非恒定
# 显示文字：先计算同日各证券间的离散程度，再在年内取平均
add_message_title(
    ax,
    "Cross-sectional dispersion is far from constant",
    subtitle="Spread across symbols within a date, averaged over the year",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：每根柱表示一年内日度横截面标准差的均值，虚线表示各年数值的中位数，约为 0.039。各柱约从 0.030 到 0.067，最高的两根出现在 2008 年和 2020 年，两者之间没有明显趋势。
show_with_alt(
    fig,
    "One bar per year of the mean daily cross-sectional standard deviation, against a dashed "
    "line at the median year near 0.039. The bars run from about 0.030 to 0.067, with the two "
    "tallest in 2008 and 2020 and no trend between them.",
)

# 显示文字：尺度：标准差之比为 `{ratio:.2f}`，按期限平方根缩放的预期值为 `{theory:.2f}`；离散程度在 `{peak['year']:.0f}` 年达到峰值 `{peak['dispersion']:.1%}`，各年中位数为 `{median_disp:.1%}`。
print(
    f"scale: std ratio {ratio:.2f} against {theory:.2f} under root-horizon scaling; "
    f"dispersion peaks at {peak['dispersion']:.1%} in {peak['year']:.0f} "
    f"against a {median_disp:.1%} median year"
)

# %% [markdown] tags=["results"]
# 在开发窗口中，月度标签的标准差是 0.0612，周度标签为 0.0311，比值为 1.97，接近按期限平方根缩放得到的 2.05。横截面离散程度远非恒定：它在 2008 年达到 6.7% 的峰值，而各年中位数为 3.9%。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 每日采样多日标签会让相邻行的远期窗口大部分重叠，所以简单行数会夸大样本所含的信息。下面测量两个量：重叠消退得多快，以及计入重叠后这些行相当于多少独立观测。`effective_sample_size` 分证券应用第 7.2 节的平均唯一性权重，因为此处要衡量的是同一只证券自身各个窗口之间的重叠。
#
# 一个 $h$ 个交易日的标签由窗口内实现的 $h$ 个收益构成，往后移一个交易日得到的新标签与之共享其中 $h-1$ 个。因此平均唯一性趋近 $1/h$，有效观测数趋近 $N/h$。
#
# 两项测量都在构造标签所用的网格 `session` 上计滞后，不能改用最终进入 `dev` 的行间位置。缺少行情柱时，保留下来的行会紧挨在一起；两个实际未共享任何收益的窗口，就可能被误算为只相隔一个交易日。

# %% [markdown]
# 下图展示重叠消退的速度。我们合并整个面板来估计，使结果反映标签本身的性质，避免受某一只 ETF 支配。

# %%
max_lag = PRIMARY_HORIZON + 4
acf = panel_autocorrelation(dev[PRIMARY_LABEL], PRIMARY_LABEL, max_lag=max_lag, bar_col="session")
n_rows, n_eff = effective_sample_size(
    dev[PRIMARY_LABEL], horizon=PRIMARY_HORIZON, bar_col="session"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(np.arange(1, max_lag + 1), acf, color=COLORS["blue"], width=0.7)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：滞后 `{PRIMARY_HORIZON}` = 期限
ax.axvline(
    PRIMARY_HORIZON,
    color=COLORS["copper"],
    linestyle=":",
    linewidth=1.5,
    label=f"lag {PRIMARY_HORIZON} = horizon",
)
# 显示文字：滞后（交易日）
ax.set_xlabel("Lag (trading sessions)")
# 显示文字：面板自相关
ax.set_ylabel("Panel autocorrelation")
# 显示文字：到达标签期限时，重叠衰减至零
# 显示文字：在开发窗口内跨整个面板汇总 `{PRIMARY_LABEL}`
add_message_title(
    ax,
    "Overlap decays to zero by the horizon",
    subtitle=f"{PRIMARY_LABEL} pooled across the panel, development window",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：柱状图给出面板自相关随交易日滞后的变化。它几乎沿直线从滞后 1 时约 0.94 降至滞后 21 时的零。垂直点线标出了标签期限；再往后柱形均停留在零附近。
show_with_alt(
    fig,
    "Bars of panel autocorrelation against lag in trading sessions, falling almost in a "
    "straight line from about 0.94 at lag 1 to zero at lag 21, where a dotted vertical line "
    "marks the label horizon. Beyond that lag the bars sit at zero.",
)

# 显示文字：`{PRIMARY_LABEL}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`（相当于 N 的 `{n_eff / n_rows:.2%}`；像本例这样充分重叠的窗口，理论比例为 `{1 / PRIMARY_HORIZON:.2%}`）。
print(
    f"{PRIMARY_LABEL}: N={n_rows:,} N_eff={n_eff:,.0f} ({n_eff / n_rows:.2%} of N, against "
    f"{1 / PRIMARY_HORIZON:.2%} for windows that overlap as fully as this one)"
)
# 显示文字：滞后一阶时的自相关为 `{acf[0]:.3f}`，达到标签期限时为 `{acf[PRIMARY_HORIZON - 1]:.3f}`。
print(f"  autocorrelation at lag one {acf[0]:.3f}, at the horizon {acf[PRIMARY_HORIZON - 1]:.3f}")

# %% [markdown] tags=["results"]
# 月度标签的 418,362 行开发数据相当于 20,017 个有效观测，占行数的 4.78%，接近如此充分重叠的窗口所对应的理论比例 4.76%。面板自相关由滞后一阶时的 0.942 降至标签期限处的 -0.019。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 建立基准下限
#
# 在开发窗口内，先用主标签检验一个信号，即假设中所说的原始动量，不做特征工程。先测量它，后面声称的改进才有可靠参照：每个工程化特征都要与一个在其诞生之前就已确定的数值比较。
#
# 此信号与后续所有特征采用同一评分方式。IC 是横截面秩相关，即比较某一天动量给 ETF 排出的顺序与其实际远期收益的顺序；先在各日期内计算，再跨日期取平均。标准误采用 HAC 修正，因为 IC 序列继承了标签的重叠，相互关联的日期不能视为独立证据。

# %% [markdown]
# 基准采用与后续特征评分完全相同的行：`03_financial_features` 只在 `(symbol, year)` 这一键值对出现在 `eligibility.csv` 中时才保留特征行，所以这里执行同样的半连接。

# %%
LOOKBACK = 126  # 两个季度，即假设中指明的动量回看窗口

eligibility = pl.read_csv(CASE_DIR / "eligibility.csv").select(
    "symbol", pl.col("eligible_year").alias("_year")
)
baseline = (
    dev[PRIMARY_LABEL]
    .with_columns(
        (pl.col("close") / pl.col("close").shift(LOOKBACK).over("symbol") - 1).alias("momentum")
    )
    .drop_nulls("momentum")
    .with_columns(pl.col("timestamp").dt.year().alias("_year"))
    .join(eligibility, on=["symbol", "_year"], how="semi")
    .drop("_year")
)

# %% [markdown]
# 一个日期能否评分取决于当天有多少只 ETF 符合资格。只在寥寥几只证券上算秩相关，结果难以区别于噪声，因此低于下述最低数量的日期不进入 IC 序列。阈值设为横截面规模中位数的一半，避免固定只数在不同规模的投资范围内含义不同。下图展示这条规则在每一天留下多少只 ETF 可供排序，以及哪些日期达不到要求。

# %%
eligible_per_date = baseline.group_by("timestamp").len().sort("timestamp")
min_obs = int(eligible_per_date["len"].median() // 2)
scored = eligible_per_date.filter(pl.col("len") >= min_obs)

dates = eligible_per_date["timestamp"].to_numpy()
counts = eligible_per_date["len"].to_numpy()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
# 显示文字：符合资格的 ETF
ax.step(dates, counts, where="post", color=COLORS["blue"], linewidth=2, label="eligible ETFs")
ax.axhline(
    min_obs, color=COLORS["copper"], linestyle="--", linewidth=1.2, label=f"minimum, {min_obs}"
)
ax.fill_between(
    dates, 0, min_obs, where=counts < min_obs, color=COLORS["copper"], alpha=0.3, step="post"
)
ax.set_ylim(0, None)
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：有报价且符合资格的 ETF 数
ax.set_ylabel("Eligible ETFs quoting")
# 这里根据结果生成副标题：在本资格筛选下，没有日期低于下限，写死副标题会让读者以为图上有一片实际并未绘制的阴影区。
_short = int((counts < min_obs).sum())
# 显示文字：符合资格的横截面规模在样本期内增加了一倍以上
# 显示文字：有 `{_short}` 个日期低于下限，没有进入 IC 序列
# 显示文字：每个存在合格横截面的日期都达到下限，均参与评分
add_message_title(
    ax,
    "The eligible cross-section more than doubles over the sample",
    subtitle=(
        f"{_short} dates fall below the minimum and contribute nothing to the IC series"
        if _short
        else "Every date carrying an eligible cross-section clears the minimum and is scored"
    ),
)
ax.legend(loc="lower right", frameon=False)
# 显示文字：阶梯线表示各日有报价的合格 ETF 数，从 2007 年初约 47 只升至 2018 年约 96 只，此后保持平稳。虚线标出最低要求 44 只；在该线涵盖的所有日期里，实际数量都高于下限。
show_with_alt(
    fig,
    "A step line of eligible ETFs quoting on each date, rising from about 47 at the start of "
    "2007 to about 96 by 2018 and flat afterwards, against a dashed line at the minimum of 44. "
    "The line is above the minimum on every date it covers.",
)

# 显示文字：有 `{eligible_per_date.height:,}` 个日期存在合格横截面；其中 `{scored.height:,}` 个达到 `{min_obs}` 只 ETF 的门槛并参与评分，日期从 `{scored['timestamp'].min()}` 至 `{scored['timestamp'].max()}`。
print(
    f"{eligible_per_date.height:,} dates carry an eligible cross-section; {scored.height:,} of "
    f"them reach {min_obs} ETFs and are scored, from {scored['timestamp'].min()} to "
    f"{scored['timestamp'].max()}"
)

# %%
ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="momentum",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 一旦打乱时间顺序，HAC 自协方差便失去意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

# 显示文字：基准：`{LOOKBACK}` 个交易日动量对 `{PRIMARY_LABEL}`，横截面下限 `{min_obs}`，合格面板 `{baseline.height:,}` 行。
print(
    f"Baseline: {LOOKBACK}-session momentum vs {PRIMARY_LABEL}, min cross-section {min_obs}, "
    f"eligible panel {baseline.height:,} rows"
)
# 显示文字：在参与评分的 `{stats['n_periods']:,}` 个日期上，平均 IC 为 `{stats['mean_ic']:.4f}`；全部 `{ic.height:,}` 个日期中有 `{ic.height - stats['n_periods']:,}` 个因横截面太小而未纳入。
print(
    f"  mean IC {stats['mean_ic']:.4f} over the {stats['n_periods']:,} scored dates, "
    f"{ic.height - stats['n_periods']:,} of the {ic.height:,} left out as too thin"
)
# 显示文字：HAC t 值 `{stats['t_stat']:.2f}`（Bartlett 核，`{stats['effective_lags']}` 阶滞后），朴素 t 值 `{stats['naive_t_stat']:.2f}`，p 值 `{stats['p_value']:.3f}`。
print(
    f"  HAC t {stats['t_stat']:.2f} (Bartlett, {stats['effective_lags']} lags), "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3f}"
)

# %% [markdown] tags=["results"]
# 在按各时点可得信息确定交易资格的面板上，`03_financial_features` 构造特征，`05_evaluation` 对这些特征评分。在达到 44 只 ETF 下限的 4,257 个日期上取平均，原始动量相对于月度标签的平均 IC 为 0.0266。每个有合格 ETF 可供排序的日期都达到了这一下限，因此从能够计算动量的第一天起就有评分。用朴素标准误计算，这一 IC 的 t 统计量为 5.06；用 HAC 标准误计算则为 1.44，对应的 p 值为 0.150。特征的 HAC t 值必须超过 1.44 这一基准，原始动量本身并未超过它。两个 t 统计量之差来自相邻月度窗口的重叠，不能算作支持该信号的证据。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 输出文件与审计记录
#
# 每个标签写入 `labels/<name>.parquet`，旁边另存一个小型 JSON 文件，记录该标签的*摘要值*（即内容哈希）、行数、键列，以及构造标签所用价格数据的摘要值。两次运行若使用不同下载数据，会写出相同的文件名，却得到不同的摘要值；据此可将保存的标签追溯到其原始数据。
#
# 建模阶段所用交叉验证折根据本文件的时间线划分，因此哪些行被写入这个文件，也决定了各折的边界。
#
# 第 7.2 节要求在标签定义结尾记录已经作出的决定：锚定价格、期限、结果何时确定、相邻两行共享多少远期窗口，以及基础发生率。下表每个标签一行，末列给出最先打开该文件的笔记本。`05_evaluation` 用月度标签给特征打分；潜在因子笔记本则使用周度变体，这是模型用来训练的第二种标签。

# %%
for label_name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{label_name}`.parquet：`{record['n_rows']:,}` 行，摘要值 `{record['digest']}`。
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %%
audit = pl.DataFrame(
    [
        {
            "label": label_name,
            "anchor": "adjusted close at t",
            "horizon": f"{horizon} sessions",
            "resolves": f"close of session t+{horizon}",
            "overlap": f"{horizon - 1} sessions",
            "mean": round(dev[label_name][label_name].mean(), 4),
            "std": round(dev[label_name][label_name].std(), 4),
            "first reader": "05_evaluation" if label_name == PRIMARY_LABEL else "11a_pca",
        }
        for label_name, horizon in HORIZONS.items()
    ]
)
audit

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签文件实际包含什么，理应覆盖哪些记录？
#
# 对刚写出的文件，有两个问题单看现有行无法回答。第一个是各列的分布特征：有多少空值，恰好等于零的比例有多大，极值偏离主体有多远，有没有恒定列。跨过某项阈值需要写一句话解释，却不能据此直接定论。
#
# 第二个问题是覆盖率，它的分母必须独立于标签。**参照是 `prices`**，即投资范围中每只 ETF 实际交易的所有交易日，原则上都可能计算出远期收益。两个标签彼此比较时，如果它们同时漏掉同一交易日，问题就会被掩盖；与价格面板比较能发现这种遗漏。
#
# 一个百分比本身无法作出决定，所以在打印数值之前，各标签先声明哪些缺失是合理的。每只证券在其历史末尾的 `horizon` 个交易日无须有远期收益，因为用来确定结果的价格超出了样本终点。这要按证券分别统计，晚上市或提前退市的基金均按自己的日期计算。最终签核需要解释余下的部分：哪些键缺在一只证券自身的历史跨度内部，而且标签期限不能解释它们？

# %%
expected_keys = prices.select(["symbol", "timestamp"]).unique()
# 显示文字：价格面板：共 `{expected_keys.height:,}` 个已交易的（证券代码，交易日）键，涵盖 `{expected_keys['symbol'].n_unique()}` 只基金和 `{expected_keys['timestamp'].n_unique()}` 个交易日。
print(
    f"price panel: {expected_keys.height:,} traded (symbol, session) keys across "
    f"{expected_keys['symbol'].n_unique()} funds and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select(["symbol", "timestamp", label_name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=["symbol", "timestamp"],
            expected=expected_keys,
            keys=["symbol", "timestamp"],
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (
                    HORIZONS[label_name],
                    f"{HORIZONS[label_name]}-session forward window past the end of the sample",
                )
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **两个标签都完整，覆盖缺口完全由标签期限解释。** 价格面板包含 470,662 个实际交易键，涵盖 100 只基金和 5,031 个交易日。`fwd_ret_21d` 的覆盖率为 99.55%，`fwd_ret_5d` 为 99.89%。每个缺失键都位于相应基金的最后一个交易日之后。〔译注：原文此处混淆了键的观测日期与标签窗口的结束日期。按前文的核验，缺失键位于各基金最后 21 个或 5 个交易日内，超出该基金历史末尾的是计算标签所需的窗口结束日期。〕100 只基金各自缺少的交易日数都恰好等于相应标签的期限，即 21 个或 5 个交易日，没有一只基金多缺一天。**所有缺口均有成因可查，输出的每个键也都能在价格面板中找到。** 两项覆盖率不同，是因为期限越长，样本末尾无法计算标签的交易日就按比例越多。这体现了选择期限时的取舍，并非数据本身的特性。
#
# **两个标签文件中均无任何一列越过分布检查阈值。** 两个标签都不是常量，均不含非有限值，取值也不集中在零点。上文会无条件标记相应异常，此处两者均未触发标记。按日采样的股票远期收益几乎不会恰好为零，其分布具有厚尾，这两个标签也呈现出这些特征。此处未做缩尾处理，模型如何处理尾部由后续建模阶段决定。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **用可交易价格将标签写成公式。** 明确从哪个时点的哪种价格算到哪个时点的哪种价格。写清之后，才能与必须按实际成交执行的回测核对。
# 2. **用断言检查远期窗口。** D 节每项性质都可能在没有报错的情况下失效，并留下看似可信的数字，例如本应为空的尾部被填入数值、窗口跨过数据缺口，以及标签跨越两只证券。
# 3. **以标签的终点切分开发窗口。** 留出期前观测但在留出期内才兑现的一行属于留出集；按观测日期过滤会把它留在开发集。
# 4. **计算各行实际提供的信息。** 窗口重叠时，行数难以代表证据量，有效样本量衡量扣除重叠后剩余多少信息。折间剔除间隔是另一个量，由远期窗口决定：$N_{eff}$ 会随采样密度和面板长度改变，间隔始终保持为标签期限。
# 5. **构造特征之前就在特征将要评分的同一批行上确定基准。** 如果给基准用的投资范围比它将要筛查的特征更广，门槛就设错了位置。横截面小到无法排序的日期，两边都不应计入。
#
# **已知局限。** 收盘到收盘的计算与回测采用的下一次开盘成交不同，此处没有测量两者的差距。本案例按事后资料选取一份固定名单，带有 `01_feasibility_analysis` 记载的幸存者偏差。基准只用一个信号和一个回看期限。
#
# **下一步**：`03_financial_features.py` 基于同一合格面板构造特征矩阵，`05_evaluation.py` 则是最先打开这些标签文件的笔记本，用主标签给这些特征打分。
