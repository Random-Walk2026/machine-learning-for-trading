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
# <a id="institutional-holdings-graph-point-in-time-13f-features"></a>
#
# # 机构持仓图：按信息实际可得时点构建 13F 特征
#
# **Docker 镜像**：`ml4t`
#
# **第 22 章：用检索增强生成开展金融研究**（第 22.8 节）
#
# 本笔记本从 13F 持仓构建机构与股票的二部图，为下游研究推导共同持股相似度、持仓拥挤度与机构持仓变化等描述指标。
#
# **学习目标**：
# - 构建归一化的机构×股票持仓矩阵，并转换为股票两两之间的余弦相似度。
# - 构造横截面的持股广度与持仓变化特征。
# - 通过机构间的相似度，识别组合重叠和策略集群。
# - 检视下游图神经网络（GNN）流程使用的股票层面特征；标准下载器负责生成，第 23 章负责使用。
#
# **对应书中内容**：第 22 章第 22.8 节（应用）。
#
# **预备知识**：原始 13F 持仓由 `data/equities/positioning/13f_download.py` 中的标准下载器生成。运行本笔记本前先执行一次下载器（或参阅 `data/equities/fundamentals/README.md`）。下载机制涉及 SEC EDGAR 提交信息 API 和 XML 持仓信息表，详见第 4 章笔记本 05。
#
# <a id="what-13f-data-exposes"></a>
#
# ## 13F 数据可以揭示什么？
#
# - **披露有延迟**：报告季度的头寸只有在向 SEC 实际提交后才可观察。
# - **管理机构层面的头寸**：各申报机构在季末持有的股票多头，可与价格数据连接，用于下游特征研究。
# - **拥挤度描述指标**：广度与集中度概括已披露持股的分布；这里没有度量平仓压力。
# - **共同持股结构**：机构与其持有股票构成二部图。股票是否由同一批机构持有，可用于相似度与聚类分析。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 以下参数确定机构范围及申报期范围。原始数据已存于磁盘；本笔记本用标准加载器读取，再缩小到所需范围。

# %%
# 中文说明
# 机构持仓图：按信息可得时点构建 13F 持仓描述指标。
"""Institutional Holdings Graph - point-in-time 13F ownership descriptors."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from polars.testing import assert_frame_equal

from data import load_13f_edges, load_13f_stock_features, load_institutional_holdings_13f
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 机构范围用一份 CIK（中央索引键）列表定义，显示名称直接从申报文件读取。CIK 才是身份标识；如果手写标签与申报主体不符，下游每张表都会把机构名字写错。这个笔记本过去就有一例：0001450144 原被标注为“Two Sigma Investments”，但使用该 CIK 申报的是 TWO SIGMA SECURITIES, LLC。这是其做市实体，与 Two Sigma Investments LP 的持仓簿不同。
#
# 要扩大分析范围，可以扩充该列表；数据文件中其他 CIK 对应的行会被筛除。

# %% tags=["parameters"]
NUM_QUARTERS = 4
MAX_INSTITUTIONS = 0

SELECTED_CIKS = [
    "0001067983",
    "0001350694",
    "0001037389",
    "0001450144",
    "0001009207",
    "0001167557",
    "0001423053",
    "0001273087",
    "0001603466",
    "0001167483",
]

# %%
if MAX_INSTITUTIONS > 0:
    SELECTED_CIKS = SELECTED_CIKS[:MAX_INSTITUTIONS]

# 显示文字：机构筛选条件：`{len(SELECTED_CIKS)}`
print(f"Institution filter: {len(SELECTED_CIKS)}")
# 显示文字：保留的季度数：`{NUM_QUARTERS}`
print(f"Quarters to retain: {NUM_QUARTERS}")

# %% [markdown]
# <a id="part-1-load-holdings-data"></a>
#
# ## 第 1 部分：加载持仓数据
#
# `data/equities/positioning/13f_download.py` 从 SEC EDGAR 获取 13F-HR 申报文件，解析每份持仓信息表，并将数据汇总为一个 `institutional_holdings.parquet` 文件，写入 `$ML4T_DATA_PATH/equities/positioning/13f/`。这里直接读取该文件，筛选出关注的机构与季度。
#
# 如果文件缺失，加载器会抛出 `DataNotFoundError`，并指出下载器及其 README 的位置。
#
# 机构数量与季度窗口决定图的密度，随后所有指标都依赖这两项设置。十家管理机构是个很小的样本，第 3 部分将展示这会怎样影响在该样本上计算的相似度。

# %%
holdings_df = load_institutional_holdings_13f()
required_provenance = {"report_date", "put_call"}
missing_provenance = required_provenance - set(holdings_df.columns)
if missing_provenance:
    raise ValueError(
        "The canonical 13F artifact lacks required SEC provenance: "
        f"{sorted(missing_provenance)}. Regenerate it with the canonical downloader."
    )
if holdings_df.schema["report_date"] != pl.Date:
    raise TypeError("Canonical 13F report_date must use the Polars Date type.")


# %% [markdown]
# 某个管理机构是否已就某季度提交申报、该季度数据何时公开，问的是*披露*情况。生成数据的程序将任何已披露的行视作已经申报的证据，因此这两个问题必须在下方期权筛选之前，从选定的持仓数据中回答：仅披露期权的机构也确实完成了申报。如果根据过滤后的数据推断覆盖范围，本笔记本可能会排除生成程序纳入的季度，结尾的一致性断言就会比较两个不同季度。

# %%
holdings_df = holdings_df.filter(pl.col("cik").is_in(SELECTED_CIKS))
disclosed_df = holdings_df
option_rows = holdings_df.filter(
    pl.col("put_call").fill_null("").cast(pl.Utf8).str.strip_chars() != ""
).height
holdings_df = holdings_df.filter(
    pl.col("put_call").fill_null("").cast(pl.Utf8).str.strip_chars() == ""
)
# 显示文字：已排除 `{option_rows:,}` 行看跌/看涨期权，仅保留股票多头记录。
print(f"Excluded {option_rows:,} put/call rows; retained long-equity rows only.")

if holdings_df["filing_date"].min().isoformat() < "2023-01-03":
    raise ValueError("Pre-2023 13F values require a thousands-to-dollars conversion.")

# 数据生成程序沿用了旧字段名 `value_thousands`，但在 2023-01-03 之后提交的 SEC 文件以美元报告市值。报告所属季度以 SEC 的 reportDate 为准，申报日期则继续作为信息可得时间。
holdings_df = holdings_df.with_columns(
    pl.col("value_thousands").cast(pl.Float64).alias("reported_value_usd"),
    pl.col("report_date").alias("report_period"),
)

# %% [markdown]
# 报告季度的数据只有在样本内最后一家机构完成该季申报后才视为可用。同一持仓信息表内出现重复 CIK/CUSIP 组合时，将持仓合计，不按行位置随意取其一。

# %%
quarter_availability = (
    disclosed_df.with_columns(pl.col("report_date").alias("report_period"))
    .group_by("report_period")
    .agg(pl.col("filing_date").max().alias("timestamp"))
)

# %% [markdown]
# 对每个 CUSIP，采用当季披露持仓价值最大的记录所给的发行人标签作统一名称；若相同，则按字典序决定。这样公司的名称不会因个别机构的空格或缩写习惯而变化。
#
# 某季度只有在所有覆盖机构均完成申报后才纳入图。申报期限为季末后 45 天，期限届满之前，最新季度可能只有较早提交的机构；若直接比较，尚未申报的机构会看似集体清仓。下载器采用相同的规则，因而本笔记本结尾的重建结果才会与其生成文件一致。

# %%
issuer_names = (
    holdings_df.group_by(["cusip", "report_period", "issuer"])
    .agg(pl.col("reported_value_usd").sum().alias("issuer_value_usd"))
    .sort(
        ["cusip", "report_period", "issuer_value_usd", "issuer"],
        descending=[False, False, True, False],
    )
    .unique(subset=["cusip", "report_period"], keep="first", maintain_order=True)
    .select("cusip", "report_period", pl.col("issuer").alias("issuer"))
)
positions_df = (
    holdings_df.group_by(["cik", "cusip", "report_period"])
    .agg(
        pl.col("company_name").sort().first().alias("company_name"),
        pl.col("reported_value_usd").sum().alias("reported_value_usd"),
        pl.col("shares").sum().alias("shares"),
    )
    .filter(pl.col("reported_value_usd") > 0)
    .join(issuer_names, on=["cusip", "report_period"], how="left")
    .join(quarter_availability, on="report_period", how="left")
)

covered_ciks = disclosed_df["cik"].n_unique()
complete_periods = (
    disclosed_df.with_columns(pl.col("report_date").alias("report_period"))
    .group_by("report_period")
    .agg(pl.col("cik").n_unique().alias("n_ciks"))
    .filter(pl.col("n_ciks") == covered_ciks)["report_period"]
    .to_list()
)
if not complete_periods:
    raise ValueError(
        f"No reporting quarter is covered by all {covered_ciks} institutions in the "
        "artifact, so no graph can be built without treating missing filers as exits."
    )
partial_periods = sorted(
    set(positions_df["report_period"].unique().to_list()) - set(complete_periods)
)
if partial_periods:
    # 显示文字：已排除 `{len(partial_periods)}` 个申报尚不完整的季度：`{', '.join((str(p) for p in partial_periods))}`
    print(
        f"Excluded {len(partial_periods)} partially filed quarter(s): "
        f"{', '.join(str(p) for p in partial_periods)}"
    )
positions_df = positions_df.filter(pl.col("report_period").is_in(complete_periods))
# 在 NUM_QUARTERS 缩小显示范围前先保留这份数据；与生成程序一致，变动表使用文件中最近两个申报完整的季度计算。
complete_positions_df = positions_df

if NUM_QUARTERS > 0:
    recent_periods = (
        positions_df["report_period"].unique().sort(descending=True).head(NUM_QUARTERS).to_list()
    )
    positions_df = positions_df.filter(pl.col("report_period").is_in(recent_periods))

assert (
    positions_df.select(pl.struct(["cik", "cusip", "report_period"]).is_duplicated().any()).item()
    is False
)

# 显示文字：合计：`{positions_df['report_period'].n_unique()}` 个报告季度、`{positions_df['cik'].n_unique()}` 家机构，共 `{len(positions_df):,}` 条汇总头寸
print(
    f"\nTotal: {len(positions_df):,} aggregated positions across "
    f"{positions_df['report_period'].n_unique()} reporting quarters and "
    f"{positions_df['cik'].n_unique()} institutions"
)

# %% [markdown]
# 每行记录的是申报文件所列的截至某季度末的持仓。仅凭这些记录，无法判断机构在两个季末之间持有哪些头寸。管理机构可以在同一季度内建仓并平仓，两笔交易都可能不会出现在披露记录中。

# %% [markdown]
# <a id="part-2-bipartite-graph-construction"></a>
#
# ## 第 2 部分：构建二部图
#
# 基础结构是一份**机构 → 股票**的边列表，边带有持仓价值和股数权重，可复用于图分析及特征导出。

# %%
# 获取各个机构与股票组合最近一次的快照
if len(positions_df) > 0:
    latest_period = positions_df["report_period"].max()
    latest_holdings = positions_df.filter(pl.col("report_period") == latest_period)

    n_inst = latest_holdings["cik"].n_unique()
    n_stocks = latest_holdings["cusip"].n_unique()
    n_edges = len(latest_holdings)

    # 显示文字：=== 二部图结构 ===
    print("=== Bipartite Graph Structure ===")
    # 显示文字：机构节点数：`{n_inst}`
    print(f"Institution nodes: {n_inst}")
    # 显示文字：股票节点数：`{n_stocks}`
    print(f"Stock nodes: {n_stocks}")
    # 显示文字：边数（持仓关系）：`{n_edges:,}`
    print(f"Edges (holdings): {n_edges:,}")
    # 显示文字：密度：`{n_edges / (n_inst * n_stocks):.4f}`
    print(f"Density: {n_edges / (n_inst * n_stocks):.4f}")
    # 显示文字：每家机构的平均持仓数：`{n_edges / n_inst:.0f}`
    print(f"Avg holdings per institution: {n_edges / n_inst:.0f}")
    # 显示文字：每只股票的平均持有机构数：`{n_edges / n_stocks:.2f}`
    print(f"Avg institutions per stock: {n_edges / n_stocks:.2f}")
else:
    latest_holdings = positions_df

# %% [markdown]
# <a id="part-3-co-ownership-analysis"></a>
#
# ## 第 3 部分：共同持股分析
#
# **核心想法**：利用披露持仓中共同的所有者，可以构建股票与股票之间的相似度图，用于：
# - 组合分散化（避免持有过多由相同机构共同持有的股票）；
# - 因子构建（将共同持股作为因子）；
# - 风险管理（识别持仓拥挤）。
#
# 解读下方相似度前，应先看上面的图密度，即所有可能的“机构—股票”边中实际存在的比例。样本有十家管理机构，每家持有数千种证券，这个比例并不小。


# %%
def build_ownership_matrix(holdings: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    # 中文说明
    # 根据披露的头寸价值构建加权的机构×股票矩阵。
    """Build an institution-by-stock matrix weighted by reported position value."""
    stocks = sorted(holdings["cusip"].unique().to_list())
    institutions = sorted(holdings["cik"].unique().to_list())
    stock_idx = {s: i for i, s in enumerate(stocks)}
    inst_idx = {c: i for i, c in enumerate(institutions)}

    ownership = np.zeros((len(institutions), len(stocks)), dtype=np.float32)
    for row in holdings.iter_rows(named=True):
        ownership[inst_idx[row["cik"]], stock_idx[row["cusip"]]] = row["reported_value_usd"]

    row_sums = ownership.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return ownership / row_sums, stocks


# %% [markdown]
# <a id="stock-co-ownership-similarity"></a>
#
# ### 股票间的共同持股相似度
#
# 将归一化的机构×股票矩阵转换为股票×股票的余弦相似度矩阵，用于分析拥挤程度与持仓重叠。


# %%
def compute_coownership_matrix(holdings: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    # 中文说明
    # 计算股票层面的共同持股相似度矩阵。
    """Compute the stock-level co-ownership similarity matrix."""
    ownership_norm, stocks = build_ownership_matrix(holdings)
    coown = ownership_norm.T @ ownership_norm
    diag = np.sqrt(np.diag(coown))
    diag[diag == 0] = 1
    similarity = coown / np.outer(diag, diag)
    return similarity, stocks


# %%
if len(latest_holdings) > 0:
    coown_matrix, stock_list = compute_coownership_matrix(latest_holdings)
    np.fill_diagonal(coown_matrix, 0)
    row_idx, col_idx = np.triu_indices_from(coown_matrix, k=1)
    pair_values = coown_matrix[row_idx, col_idx]

    ownership_norm, _ = build_ownership_matrix(latest_holdings)
    holder_counts = (ownership_norm > 0).sum(axis=0)

    # 显示文字：=== 共同持股矩阵 ===
    print("=== Co-Ownership Matrix ===")
    # 显示文字：形状：`{coown_matrix.shape}`，涵盖 `{len(pair_values):,}` 对不同股票
    print(f"Shape: {coown_matrix.shape} over {len(pair_values):,} distinct stock pairs")
    # 显示文字：没有任何共同持有机构的股票对占比：`{(pair_values == 0).mean():.1%}`
    print(f"Pairs sharing no holder at all: {(pair_values == 0).mean():.1%}")
    # 显示文字：相似度低于 1% 的股票对占比：`{(pair_values < 0.01).mean():.1%}`
    print(f"Pairs below 1% similarity:      {(pair_values < 0.01).mean():.1%}")
    # 显示文字：相似度达到或超过 0.999 的股票对占比：`{(pair_values >= 0.999).mean():.1%}`
    print(f"Pairs at or above 0.999:        {(pair_values >= 0.999).mean():.1%}")

# %% [markdown]
# <a id="why-so-many-pairs-sit-at-the-maximum"></a>
#
# ### 为什么大量股票对都达到最高相似度？
#
# 相似度是矩阵中两列的余弦，而矩阵每行代表一家机构，总共仅十家。如果某只股票只被其中一家持有，它的向量就沿一条坐标轴。只要两只股票都是由同一家机构独家持有，它们的余弦就恰好为 1。这不意味着两只股票具有投资者通常理解的相似性，只是关于两者的证据都只有一个维度，恰好还是同一个维度。
#
# 下方统计展示这会怎样影响排名顶部。

# %%
if len(latest_holdings) > 0:
    saturated = pair_values >= 0.999
    single_holder_share = float((holder_counts == 1).mean())
    if saturated.any():
        endpoints = np.concatenate(
            [holder_counts[row_idx[saturated]], holder_counts[col_idx[saturated]]]
        )
        one_holder_endpoints = float((endpoints == 1).mean())
        # 显示文字：恰好只有一家机构持有的股票：`{(holder_counts == 1).sum():,}` / `{len(holder_counts):,}`（`{single_holder_share:.0%}`）
        print(
            f"Stocks held by exactly one institution: {(holder_counts == 1).sum():,} of "
            f"{len(holder_counts):,} ({single_holder_share:.0%})"
        )
        # 显示文字：相似度 >= 0.999 的股票对数：`{int(saturated.sum()):,}`
        print(f"Pairs at similarity >= 0.999: {int(saturated.sum()):,}")
        # 显示文字：这些股票对的端点中，`{one_holder_endpoints:.0%}` 为仅一家机构持有的股票
        print(f"  of their endpoints, {one_holder_endpoints:.0%} are single-holder stocks")
        # 显示文字：各端点股票的持有机构数中位数：`{int(np.median(endpoints))}`
        print(f"  median holders per endpoint: {int(np.median(endpoints))}")

# %% [markdown]
# 因此，所谓“共同持股相似度最高的一对”并不是这两只证券独有的事实；它只是从大量并列者中任意选出的一对。早期版本甚至将其打印到小数点后三位，好像真发现了什么。
#
# 显而易见的改进是设置最低持有机构数。下面扫描不同门槛，看看能改善多少，以及仍有哪些问题没有解决。

# %%
if len(latest_holdings) > 0:
    floor_rows = []
    for floor in (1, 2, 3, 5, 8):
        eligible = np.flatnonzero(holder_counts >= floor)
        if len(eligible) < 2:
            continue
        block = coown_matrix[np.ix_(eligible, eligible)]
        upper = block[np.triu_indices_from(block, k=1)]
        columns = ownership_norm[:, eligible]
        top_share = columns.max(axis=0) / columns.sum(axis=0)
        floor_rows.append(
            {
                "min_holders": floor,
                "stocks": len(eligible),
                "pairs_at_or_above_0999_pct": round(100 * float((upper >= 0.999).mean()), 4),
                "max_similarity": round(float(upper.max()), 4),
                "median_top_holder_share": round(float(np.median(top_share)), 2),
            }
        )
    display(pl.DataFrame(floor_rows))

# %% [markdown]
# 要求更多持有机构会显著减少饱和。在下面各行中，达到量表顶端的股票对比例下降了多个数量级；但只有把门槛抬高到所剩股票很少时，这个比例才会降到零。最后一列解释了原因。
#
# 余弦受最大分量主导，而不单取决于非零分量的个数。如果有五家机构持有某只股票，但其中一家占绝大部分持股，那么就本指标而言，它仍近似一维向量。如果两只这样的股票共享同一家主导机构，无论其他四家怎样配置，它们的得分都会接近 1。随着门槛上升，最大持有者所占比例的中位数下降，这才是扫描结果背后的机制：提高最低持有者数时，附带筛出了持仓较分散的股票。
#
# 下面列出最低持有机构数设为全部机构一半时得分最高的一对，同时打印各自最大的单一机构权重，供读者检验这一现象。

# %%
if len(latest_holdings) > 0:
    min_holders = max(2, latest_holdings["cik"].n_unique() // 2)
    eligible = holder_counts >= min_holders
    pair_ok = eligible[row_idx] & eligible[col_idx]
    if pair_ok.any():
        candidates = np.flatnonzero(pair_ok)
        best = candidates[np.argmax(pair_values[candidates])]
        stock_a, stock_b = stock_list[row_idx[best]], stock_list[col_idx[best]]
        name_a = latest_holdings.filter(pl.col("cusip") == stock_a)["issuer"].first()
        name_b = latest_holdings.filter(pl.col("cusip") == stock_b)["issuer"].first()
        column_a = ownership_norm[:, row_idx[best]]
        column_b = ownership_norm[:, col_idx[best]]
        # 显示文字：至少有 `{min_holders}` 家机构持有的股票中，共同持股相似度最高的一对：
        print(f"Highest co-ownership among stocks held by at least {min_holders} managers:")
        # 显示文字：`{name_a}`（`{stock_a}`），持有机构数 `{holder_counts[row_idx[best]]}`，最大权重 `{column_a.max() / column_a.sum():.0%}`
        print(
            f"  {name_a} ({stock_a}), {holder_counts[row_idx[best]]} holders, "
            f"largest weight {column_a.max() / column_a.sum():.0%}"
        )
        # 显示文字：`{name_b}`（`{stock_b}`），持有机构数 `{holder_counts[col_idx[best]]}`，最大权重 `{column_b.max() / column_b.sum():.0%}`
        print(
            f"  {name_b} ({stock_b}), {holder_counts[col_idx[best]]} holders, "
            f"largest weight {column_b.max() / column_b.sum():.0%}"
        )
        print(f"  Similarity: {pair_values[best]:.5f}")
    else:
        # 显示文字：没有任何一对股票均由至少 `{min_holders}` 家机构持有。
        print(f"No pair of stocks is held by {min_holders} or more managers.")

# %% [markdown]
# 这一相似度衡量的仍是已披露组合权重的一致程度，没有度量收益的共同变动。
#
# 值得从本节带走的检查方法，不是记住某个最低持有者数，而是在用短向量计算相似度时同时报告集中度。两项一起看，才能判断结果实际上依赖一个还是多个有效观测，单凭相似度看不出来。

# %% [markdown]
# <a id="part-4-institutional-ownership-change"></a>
#
# ## 第 4 部分：机构持仓变化
#
# **构造方法**：汇总机构持仓在季度之间的变化。本笔记本仅构造指标。该特征能否预测未来收益，是后续第 11、12 章（11/12）流程需要与价格数据结合检验的经验问题，这里不作预测能力的断言。

# %% [markdown]
# <a id="select-comparable-quarter-snapshots"></a>
#
# ### 选择可比较的季度快照
#
# 在连接最近两个报告期前，先重命名各期的专属字段。


# %%
def select_stock_quarter(df: pl.DataFrame, period, suffix: str) -> pl.DataFrame:
    return df.filter(pl.col("report_period") == period).select(
        "cusip",
        pl.col("issuer_name").alias(f"issuer_{suffix}"),
        pl.col("quarter_value_usd").alias(f"value_{suffix}_usd"),
        pl.col("n_institutions").alias(f"n_institutions_{suffix}"),
    )


# %%
if len(complete_positions_df) > 0 and complete_positions_df["report_period"].n_unique() > 1:
    stock_quarter = complete_positions_df.group_by(["cusip", "report_period"]).agg(
        pl.col("issuer").first().alias("issuer_name"),
        pl.col("reported_value_usd").sum().alias("quarter_value_usd"),
        pl.col("cik").n_unique().alias("n_institutions"),
        pl.col("timestamp").max().alias("timestamp"),
    )
    comparison_periods = stock_quarter["report_period"].unique().sort(descending=True).head(2)
    current_period, prior_period = comparison_periods.to_list()
    current_availability = complete_positions_df.filter(pl.col("report_period") == current_period)[
        "timestamp"
    ].max()
    prior = select_stock_quarter(stock_quarter, prior_period, "q1")
    current = select_stock_quarter(stock_quarter, current_period, "q2")
    qoq = (
        prior.join(current, on="cusip", how="full", coalesce=True)
        .with_columns(
            pl.coalesce("issuer_q2", "issuer_q1").alias("issuer_name"),
            pl.lit(current_availability).alias("timestamp"),
            pl.col("value_q1_usd").fill_null(0),
            pl.col("value_q2_usd").fill_null(0),
            pl.col("n_institutions_q1").fill_null(0),
            pl.col("n_institutions_q2").fill_null(0),
        )
        .with_columns(
            (pl.col("value_q2_usd") - pl.col("value_q1_usd")).alias("value_change_usd"),
            pl.max_horizontal("n_institutions_q1", "n_institutions_q2").alias("n_institutions"),
            pl.when(pl.col("value_q1_usd") > 0)
            .then((pl.col("value_q2_usd") - pl.col("value_q1_usd")) / pl.col("value_q1_usd"))
            .otherwise(None)
            .alias("pct_change"),
        )
    )
else:
    qoq = None
    # 显示文字：需要多个季度才能分析持仓变化
    print("Need multiple quarters for ownership-change analysis")

# %% [markdown]
# <a id="inspect-ownership-change-leaders-and-exits"></a>
#
# ### 查看持仓增减居前的股票及清仓记录
#
# 利用季度环比变动表，识别机构整体增持、减持、新建仓和完全清仓的股票。
#
# 比较时选取所有样本内机构均已提交申报的最近两个季度。这样，即使某家机构在最新季度缺报，也不会把它此前披露的大批头寸误判为已清仓。

# %%
if qoq is not None:
    # 显示文字：=== 机构持仓变化 ===
    print("=== Institutional Ownership Changes ===")

    top_buys = (
        qoq.filter(pl.col("value_change_usd") > 0)
        .sort("value_change_usd", descending=True)
        .head(10)
    )
    # 显示文字：机构增持前 10 名（按美元市值变动）：
    print("\nTop 10 Institutional Buys (by $ change):")
    print(
        top_buys.select(
            [
                "issuer_name",
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "n_institutions",
                "value_q1_usd",
                "value_q2_usd",
                "value_change_usd",
            ]
        ).head(10)
    )

    top_sells = qoq.filter(pl.col("value_change_usd") < 0).sort("value_change_usd").head(10)
    # 显示文字：机构减持前 10 名（按美元市值变动）：
    print("\nTop 10 Institutional Sells (by $ change):")
    print(
        top_sells.select(
            [
                "issuer_name",
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "n_institutions",
                "value_q1_usd",
                "value_q2_usd",
                "value_change_usd",
            ]
        ).head(10)
    )

    new_positions = qoq.filter(pl.col("value_q1_usd") == 0).filter(pl.col("value_q2_usd") > 0)
    exits = qoq.filter(pl.col("value_q2_usd") == 0).filter(pl.col("value_q1_usd") > 0)
    # 显示文字：新建头寸数：`{len(new_positions)}`
    print(f"\nNew positions initiated: {len(new_positions)}")
    # 显示文字：完全退出的头寸数：`{len(exits)}`
    print(f"Complete exits: {len(exits)}")

# %% [markdown]
# 新建头寸和完全退出都是相对零披露价值定义的。机构持仓向上或向下跨过披露门槛时，也会在数据中显示为其中一种情形。

# %% [markdown]
# <a id="part-5-crowding-descriptors"></a>
#
# ## 第 5 部分：拥挤度描述指标
#
# 每只股票使用两个量。**广度**是样本内持有它的管理机构数。**所有权 HHI** 是各机构占披露持仓价值比例的赫芬达尔指数；各机构持有金额接近时，它趋近持有者数量的倒数，若由某一家独占，则趋近一。
#
# 下方的拥挤度得分用广度除以 HHI，两个量共同决定排名。机构数决定上限：若 `n` 家机构等额持有，HHI 为 `n` 的倒数，得分为 `n` 的平方，这是给定持有者数能达到的最高分。集中度会将股票的得分拉低到该上限之下，有时足以使持有者更少的股票排名反而更高。例如三家等额持有得到九分；若四家持有但一家占了几乎全部，得分只有约四分。
#
# 因此，该得分只给出这一管理机构范围内的描述性排序。数值没有单位，放到该范围以外也没有意义。解读时要结合旁边两项组成指标。本笔记本没有观测任何交易、清仓行为或价格冲击。

# %%
if len(latest_holdings) > 0:
    crowding = latest_holdings.group_by("cusip").agg(
        [
            pl.col("issuer").first().alias("issuer_name"),
            pl.col("cik").n_unique().alias("n_institutions"),
            pl.col("reported_value_usd").sum().alias("total_inst_value_usd"),
            # 所有权 HHI（越低表示持仓越分散，在本指标定义下拥挤度越高）
            (pl.col("reported_value_usd") / pl.col("reported_value_usd").sum())
            .pow(2)
            .sum()
            .alias("ownership_hhi"),
        ]
    )

# %%
if len(latest_holdings) > 0:
    crowding = crowding.with_columns(
        # 拥挤度得分：机构越多、集中度越低，得分越高
        (pl.col("n_institutions") / pl.col("ownership_hhi").clip(lower_bound=0.01)).alias(
            "crowding_score"
        )
    )
    if not crowding.select(
        pl.all_horizontal(
            pl.col("ownership_hhi").is_finite(), pl.col("crowding_score").is_finite()
        ).all()
    ).item():
        raise RuntimeError(
            "Crowding descriptors must be finite for every retained equity position."
        )
    crowding = crowding.sort(
        ["crowding_score", "total_inst_value_usd", "cusip"],
        descending=[True, True, False],
    )

    # 显示文字：=== 拥挤度描述指标 ===
    print("=== Crowding Descriptors ===")
    # 显示文字：最拥挤的头寸（许多基金以相近权重持有）：
    print("\nMost crowded positions (held by many funds with similar weights):")
    print(
        crowding.select(
            [
                "issuer_name",
                # 同一公司的两种股份类别有不同的 CUSIP，因此对应两行。若省略标识符，两行就像是重复记录。
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "n_institutions",
                "total_inst_value_usd",
                "ownership_hhi",
                "crowding_score",
            ]
        ).head(15)
    )

    # 集中持仓（基金少、仓位确信程度高）
    concentrated = crowding.filter(pl.col("n_institutions") == 1).sort(
        "total_inst_value_usd", descending=True
    )
    # 显示文字：集中持仓（仅一家基金持有的头寸）：`{len(concentrated)}`
    print(f"\nConcentrated bets (single-fund positions): {len(concentrated)}")
    if len(concentrated) > 0:
        display(
            concentrated.select(
                "issuer_name",
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "total_inst_value_usd",
            ).head(10)
        )

# %% [markdown]
# 得分高意味着这些机构中多数都持有该股票，且所持金额相近。这种结构是否预示平仓压力，要用价格数据实际检验；本例没有使用价格数据。

# %% [markdown]
# <a id="part-6-institution-similarity-network"></a>
#
# ## 第 6 部分：机构相似度网络
#
# 哪些机构的组合相似？可用于：
# - 识别策略集群；
# - 比较共同披露的持仓；
# - 理解市场结构。


# %%
def build_portfolio_vectors(
    holdings: pl.DataFrame,
) -> tuple[list[str], dict[str, str], dict[str, np.ndarray]]:
    # 中文说明
    # 构建以机构 CIK 为键的归一化投资组合向量。
    """Build normalized portfolio vectors keyed by institution CIK."""
    stocks = sorted(holdings["cusip"].unique().to_list())
    institutions = sorted(holdings["cik"].unique().to_list())
    inst_names = {
        row["cik"]: row["company_name"]
        for row in holdings.select(["cik", "company_name"])
        .sort(["cik", "company_name"])
        .unique(subset="cik", keep="first", maintain_order=True)
        .iter_rows(named=True)
    }

    stock_idx = {s: i for i, s in enumerate(stocks)}

    # 构建投资组合向量
    portfolios = {}
    for inst in institutions:
        inst_holdings = holdings.filter(pl.col("cik") == inst)
        vec = np.zeros(len(stocks))
        total_val = inst_holdings["reported_value_usd"].sum()
        if total_val > 0:
            for row in inst_holdings.iter_rows(named=True):
                vec[stock_idx[row["cusip"]]] = row["reported_value_usd"] / total_val
        portfolios[inst] = vec

    return institutions, inst_names, portfolios


# %% [markdown]
# <a id="pairwise-institution-similarity"></a>
#
# ### 机构两两之间的相似度
#
# 复用归一化的组合向量，计算机构之间的余弦相似度。这里突出显示的是策略之间的持仓重叠，不同于股票层面的共同持股。
# %%
def compute_institution_similarity(holdings: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 根据组合持仓重叠计算各机构的两两相似度。
    """Compute pairwise similarity between institutions based on portfolio overlap."""
    institutions, inst_names, portfolios = build_portfolio_vectors(holdings)

    # 计算两两余弦相似度
    similarities = []
    for i, inst1 in enumerate(institutions):
        for inst2 in institutions[i + 1 :]:
            v1, v2 = portfolios[inst1], portfolios[inst2]
            norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if norm1 > 0 and norm2 > 0:
                sim = np.dot(v1, v2) / (norm1 * norm2)
            else:
                sim = 0

            similarities.append(
                {
                    "inst1": inst_names.get(inst1, inst1),
                    "inst2": inst_names.get(inst2, inst2),
                    "similarity": sim,
                }
            )

    return pl.DataFrame(similarities).sort(
        ["similarity", "inst1", "inst2"],
        descending=[True, False, False],
    )


# %%
if len(latest_holdings) > 0 and latest_holdings["cik"].n_unique() > 1:
    inst_similarity = compute_institution_similarity(latest_holdings)

    # 显示文字：=== 机构相似度（组合持仓重叠）===
    print("=== Institution Similarity (Portfolio Overlap) ===")
    # 显示文字：相似度最高的机构对：
    print("\nMost similar pairs:")
    display(inst_similarity.head(10))

    # 显示文字：相似度最低的机构对（分散化效果最大）：
    print("\nLeast similar pairs (most diversifying):")
    display(inst_similarity.tail(5))

# %% [markdown]
# 这里比较的是机构的投资组合权重向量，每个向量都有数千个维度，因此相似度不会像股票层面的相似度那样饱和。它衡量的是已披露的股票多头持仓权重有多一致。对这些机构中的大多数而言，这些持仓只占其所管理投资组合的一部分。

# %% [markdown]
# <a id="part-7-visualization"></a>
#
# ## 第 7 部分：可视化
#
# 以下图表将持仓图转换为组合诊断，将广度、持仓确信程度、拥挤度和持仓变化分别呈现，供研究者检查。

# %%
if len(latest_holdings) > 0:
    # 图 1：各机构的持仓分布
    inst_stats = (
        latest_holdings.group_by(["cik", "company_name"])
        .agg(
            [
                pl.col("cusip").n_unique().alias("n_holdings"),
                (pl.col("reported_value_usd").sum() / 1e9).alias("total_value_usd_bn"),
            ]
        )
        .with_columns(pl.col("company_name").alias("institution_name"))
        .sort("total_value_usd_bn")
    )

    fig1 = go.Figure(
        go.Bar(
            x=inst_stats["total_value_usd_bn"],
            y=inst_stats["institution_name"],
            orientation="h",
            marker_color=COLORS["blue"],
            customdata=inst_stats["n_holdings"],
            hovertemplate="%{y}<br>Value: $%{x:.1f}B<br>Positions: %{customdata}<extra></extra>",
        )
    )
    # 显示文字：最近完整季度各管理机构披露的头寸价值
    # 显示文字：披露的头寸价值（十亿美元）
    fig1.update_layout(
        title="Disclosed position value by manager, latest complete quarter",
        xaxis_title="Reported position value (USD billions)",
        yaxis_title=None,
        height=500,
        showlegend=False,
        margin=dict(l=200),
    )
    # 显示文字：水平条形图展示十家管理机构披露的股票多头价值，单位为十亿美元，最长的条形在上方。伯克希尔·哈撒韦明显领先，AQR Capital 位居其后。Citadel、Millennium 与 D. E. Shaw 彼此接近，约为伯克希尔的一半。Renaissance、Point72、Tiger Global 和 Bridgewater 又短一截，Two Sigma Securities 位列最后，条形几乎与零无法区分。
    show_plotly_with_alt(
        fig1,
        "A horizontal bar chart of ten managers' disclosed long-equity value in billions of "
        "dollars, longest at the top. Berkshire Hathaway leads by a wide margin, AQR Capital "
        "follows, then Citadel, Millennium and D. E. Shaw close together at about half "
        "Berkshire's length. Renaissance, Point72, Tiger Global and Bridgewater are shorter "
        "again, and Two Sigma Securities is last with a bar barely distinguishable from zero.",
    )

# %% [markdown]
# 条长表示披露金额，光标悬停时可以看到持仓个数。披露金额不大但持仓面广的机构可能持有许多小头寸；披露金额很大但持仓面窄的机构可能仅持有少数大头寸。单看条长无法区分这两种情况。

# %%
if len(latest_holdings) > 0:
    # 图 2：所有机构的主要持仓
    top_stocks = (
        latest_holdings.group_by("cusip")
        .agg(
            [
                pl.col("issuer").first().alias("issuer"),
                pl.col("cik").n_unique().alias("n_institutions"),
                (pl.col("reported_value_usd").sum() / 1e9).alias("total_value_usd_bn"),
            ]
        )
        .sort(
            ["n_institutions", "total_value_usd_bn", "cusip"],
            descending=[True, True, False],
        )
        .head(20)
        .with_columns(
            (pl.col("issuer") + pl.lit(" [") + pl.col("cusip").str.slice(-4) + pl.lit("]")).alias(
                "display_label"
            )
        )
    )

# %% [markdown]
# 使用水平条形图绘制按广度优先规则确定的持仓。标签中的 CUSIP 后缀确保每个类别名称都唯一。

# %%
if len(latest_holdings) > 0:
    top_stocks_pd = top_stocks.sort("total_value_usd_bn", descending=False).to_pandas()
    fig2 = go.Figure(
        go.Bar(
            x=top_stocks_pd["total_value_usd_bn"],
            y=top_stocks_pd["display_label"],
            orientation="h",
            marker_color=COLORS["blue"],
            customdata=top_stocks_pd["n_institutions"],
            hovertemplate="%{y}<br>Value: $%{x:.1f}B<br>Managers: %{customdata}<extra></extra>",
        )
    )
    # 显示文字：披露持有机构数最多的二十项头寸
    # 显示文字：披露的头寸价值（十亿美元）
    fig2.update_layout(
        title="The twenty most broadly held disclosed positions",
        xaxis_title="Reported position value (USD billions)",
        yaxis_title=None,
        height=600,
        margin=dict(l=330),
    )
    # 显示文字：水平条形图展示二十项持仓，以发行人名称加 CUSIP 最后四位标记各项，最长的条形置于最上方。苹果公司的条形约为第二名的两倍长，前五名之后长度迅速下降，最后几项接近零。有两行使用相同的发行人名称但 CUSIP 后缀不同，因为它们是该公司的两种股份类别。
    show_plotly_with_alt(
        fig2,
        "A horizontal bar chart of twenty holdings, each labelled with the issuer name and the "
        "last four characters of its CUSIP, longest at the top. Apple is roughly twice the "
        "length of the second bar and the lengths fall away steeply after the first five, with "
        "the last several close to zero. Two rows carry the same issuer name with different "
        "CUSIP suffixes, which are its two share classes.",
    )

# %% [markdown]
# 入选标准先看持股广度，再看持仓价值。因此条形按长度的排序并非当初选出这二十项的顺序。广度可以描述哪些机构披露一只股票，却不能证明它未来会怎样表现。

# %% [markdown]
# 这里按变动幅度的绝对值选取持仓，增减两个方向都纳入考虑。如果按带符号的变动值从大到小排序并取前几项，图中就只会出现披露市值增加的持仓，而横纵两条零线却会引导读者按四个象限解读这张图。

# %%
if qoq is not None and len(qoq) > 0:
    momentum_plot = (
        qoq.filter(pl.col("n_institutions") >= 2)
        .filter(pl.col("pct_change").is_not_null())
        .sort(pl.col("value_change_usd").abs(), descending=True)
    )

    if len(momentum_plot) > 0:
        mom_pd = momentum_plot.head(50).to_pandas()
        mom_pd["pct_change_pct"] = (100 * mom_pd["pct_change"]).clip(lower=-100, upper=500)
        mom_pd["value_change_usd_bn"] = mom_pd["value_change_usd"] / 1e9
        fig3 = go.Figure(
            go.Scatter(
                x=mom_pd["pct_change_pct"],
                y=mom_pd["value_change_usd_bn"],
                mode="markers",
                marker=dict(color=COLORS["blue"], size=9, opacity=0.75),
                text=mom_pd["issuer_name"],
                hovertemplate=(
                    "%{text}<br>Change: %{x:.1f}%<br>Value change: $%{y:.2f}B<extra></extra>"
                ),
            )
        )
        # 显示文字：季度持仓环比变化：百分比与美元金额对照
        # 显示文字：披露价值变化（%，截取至 [-100, 500]）
        # 显示文字：披露价值变化（十亿美元）
        fig3.update_layout(
            title="Quarter-over-quarter ownership change, percentage against dollars",
            xaxis_title="Change in reported value (%, clipped to [-100, 500])",
            yaxis_title="Change in reported value (USD billions)",
            height=520,
            showlegend=False,
        )
        fig3.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
        fig3.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
        # 显示文字：散点图展示五十项持仓。横轴为披露价值变化百分比，纵轴为变化的美元金额（十亿美元），两轴均在零处标出虚线。大部分点位于纵轴数值接近零的低位带状区域，却横跨整个百分比轴；有两点百分比变动不大，但金额远高于带状区域，另有两点位于百分比轴最右端，金额变化却很小。两轴对同一批持仓给出了不同排序。
        show_plotly_with_alt(
            fig3,
            "A scatter of fifty holdings, percentage change in reported value on the horizontal "
            "axis against dollar change in billions on the vertical, with dashed reference lines at "
            "zero on both. The points form a low band close to the horizontal zero line and spread "
            "the full width of the percentage axis; two sit far above the band at a modest "
            "percentage change, and two sit at the far right of the percentage axis with a small "
            "dollar change. The two axes rank the same holdings differently.",
        )

# %% [markdown]
# 图中为按美元金额变化绝对值选出的最大五十项，包含正反两个方向。横轴按轴标签注明的边界截断，因此落在两端边缘的点表示达到或超过界限，未必恰好等于边界值。
#
# 两个轴之所以同时展示，正是因为它们的排序不同。小基数上的巨大百分比变化仍可能只对应很小的美元金额，最靠右的点并不是最高的点。

# %% [markdown]
# <a id="part-8-feature-engineering-for-ml-models"></a>
#
# ## 第 8 部分：为机器学习模型构造特征
#
# 根据各时点实际可得的信息生成特征，可与价格数据连接并验证。

# %%
if len(latest_holdings) > 0:
    # 用于机器学习的股票层面特征
    stock_features = (
        latest_holdings.group_by("cusip")
        .agg(
            [
                pl.col("issuer").first().alias("issuer_name"),
                # 持股广度
                pl.col("cik").n_unique().alias("n_inst_holders"),
                # 持仓市值集中度
                pl.col("reported_value_usd").sum().alias("total_inst_value_usd"),
                pl.col("reported_value_usd").mean().alias("avg_position_size_usd"),
                pl.col("reported_value_usd").std().fill_null(0).alias("position_size_std_usd"),
                pl.col("timestamp").max().alias("timestamp"),
                # 所有权集中度（HHI）
                (pl.col("reported_value_usd") / pl.col("reported_value_usd").sum())
                .pow(2)
                .sum()
                .alias("ownership_hhi"),
            ]
        )
        .with_columns(
            [
                # 广度的分母采用图中的管理机构数，与数据生成程序一致。
                (pl.col("n_inst_holders") / latest_holdings["cik"].n_unique()).alias(
                    "inst_coverage_pct"
                ),
                (
                    pl.col("position_size_std_usd")
                    / pl.col("avg_position_size_usd").clip(lower_bound=1)
                ).alias("position_cv"),
            ]
        )
        .sort("cusip")
    )

    # 显示文字：=== 用于机器学习的股票层面特征 ===
    print("=== Stock-Level Features for ML ===")
    # 显示文字：已为 `{len(stock_features)}` 只股票生成特征
    print(f"Features generated for {len(stock_features)} stocks")
    # 显示文字：特征汇总：
    print("\nFeature summary:")
    print(stock_features.describe())

# %% [markdown]
# 每项特征都描述某个季末的情况，但只有到信息实际可得的时间戳才可以使用。这里没有确定任何一项特征在披露后能保持多久的信息价值。
# %%
if len(latest_holdings) > 0:
    # 如具备数据，添加持仓动量特征
    if qoq is not None and len(qoq) > 0:
        momentum_features = qoq.select(
            [
                "cusip",
                pl.col("value_change_usd").alias("inst_value_change_usd"),
                pl.col("pct_change").alias("inst_pct_change"),
            ]
        )
        stock_features = (
            stock_features.join(momentum_features, on="cusip", how="left")
            .with_columns(pl.col("inst_value_change_usd").fill_null(0))
            .sort("cusip")
        )
        # 显示文字：已加入持仓动量特征
        print("Added momentum features")
    else:
        # 仅有一个完整季度时，生成程序仍输出这两列；此处保持一致。
        stock_features = stock_features.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("inst_value_change_usd"),
            pl.lit(None, dtype=pl.Float64).alias("inst_pct_change"),
        ).sort("cusip")
        # 显示文字：只有一个完整季度：两列动量字段分别输出为 0.0 / null
        print("Single complete quarter: momentum columns emitted as 0.0 / null")

    display(stock_features.head(10))

# %% [markdown]
# <a id="canonical-artifact-parity"></a>
#
# ### 核对标准数据文件的一致性
#
# 确认下载器生成的最近季度边列表和特征文件与上方重建的对象相同，而不是较早的过时快照。

# %%
if len(latest_holdings) > 0:
    expected_edges = latest_holdings.select(
        pl.col("cik").alias("institution_id"),
        pl.col("cusip").alias("stock_id"),
        pl.col("company_name").alias("institution_name"),
        pl.col("issuer").alias("stock_name"),
        pl.col("reported_value_usd").alias("weight_value"),
        pl.col("shares").alias("weight_shares"),
        pl.col("report_period").alias("report_date"),
        "timestamp",
    )
    canonical_edges = load_13f_edges()
    canonical_features = load_13f_stock_features()
    assert_frame_equal(
        expected_edges.sort(["institution_id", "stock_id"]),
        canonical_edges.sort(["institution_id", "stock_id"]),
        check_row_order=True,
    )
    assert_frame_equal(
        stock_features.sort("cusip"),
        canonical_features.sort("cusip"),
        check_row_order=True,
        rel_tol=1e-6,
    )
    # 显示文字：标准边列表与股票特征文件的一致性：通过
    print("Canonical edge and stock-feature artifact parity: PASS")

# %% [markdown]
# 上方的断言是本节的重点：本笔记本重建下载器写入的数据，并检查两张表是否相等，让读者可以了解随附文件的生成方式。两者如果发生偏离，会在此处直接报错，而不会等到第 23 章才表现为一个令人费解的数字。

# %% [markdown]
# <a id="part-9-artifacts-on-disk"></a>
#
# ## 第 9 部分：磁盘上的数据文件
#
# 标准下载器将持仓、边列表、股票特征、共同持股矩阵及股票清单等所有图数据写入 `$ML4T_DATA_PATH/equities/positioning/13f/`。第 23 章的笔记本通过 `load_13f_edges()` 和 `load_13f_stock_features()` 直接读取这些文件。本笔记本读取持仓文件；上面推导的各张表只用于检查与教学，不负责生成标准文件。

# %%
# 显示文字：=== 标准 13F 数据文件 ===
print("=== Canonical 13F Artifacts ===")
print("Writer:    data/equities/positioning/13f_download.py")
# 显示文字：位置：$ML4T_DATA_PATH/equities/positioning/13f/
print("Location:  $ML4T_DATA_PATH/equities/positioning/13f/")
print("Files:     institutional_holdings.parquet")
print("           institution_stock_edges.parquet")
print("           stock_features.parquet")
print("           coownership_matrix.npy")
print("           coownership_stocks.txt")
print("Loaders:   load_institutional_holdings_13f(), load_13f_edges(),")
print("           load_13f_stock_features()")

# %% [markdown]
# <a id="results-interpretation"></a>
#
# ## 解读结果
#
# **共同持股结构。** 这张图并不稀疏。解读所需的量已在第 2 和第 3 部分打印出来，包括二部图密度、没有任何共同持有机构的股票对所占比例，以及相似度处于顶端的股票对所占比例。十家大型管理机构各持有数千只股票，会形成连接较密的图；而每只股票仅用十个数字描述，容易使相似度饱和。这两种性质都取决于所选机构范围。扩大范围，结果也会变化。
#
# **机构持仓变化。** 季度环比变动描述了在所有纳入机构均完成申报的最近两个季度之间，汇总披露持仓如何变化。可得时间戳记录这份快照何时变得可观察。这里没有主张或检验变化的持续性，也没有检验它与未来收益的关系。
#
# **拥挤度。** 得分等于广度除以所有权集中度。正如第 5 部分所示，持有者数的平方决定得分上限；集中度会将得分拉低，甚至可能让更少但等权的持有者胜过更多却高度不均衡的持有者。这个得分描述的是披露结构，没有观测平仓或价格冲击，数值尺度也仅在本机构范围内有意义。

# %% [markdown]
# <a id="summary-what-we-can-do-with-13f-data"></a>
#
# ## 总结：可以用 13F 数据做什么？
#
# <a id="implemented-features"></a>
#
# ### 已实现的特征
#
# | 特征 | 说明 | 用途 |
# |---------|-------------|----------|
# | `n_inst_holders` | 持有该股票的机构数 | 拥挤风险 |
# | `total_inst_value_usd` | 披露的头寸总价值（美元） | 持仓规模 |
# | `ownership_hhi` | 所有权集中度 | 拥挤风险 |
# | `inst_value_change_usd` | 价值的季度环比变化 | 持仓变化 |
# | `inst_pct_change` | 披露价值的相对变动 | 持仓变化 |
# | 共同持股矩阵 | 股票之间的相似度 | 聚类、图神经网络 |

# %%
# 显示文字：=== 分析汇总 ===
print("\n=== Analysis Summary ===")
if len(positions_df) > 0:
    print(f"Institutions: {positions_df['cik'].n_unique()}")
    # 显示文字：不同股票数：`{positions_df['cusip'].n_unique()}`
    print(f"Unique stocks: {positions_df['cusip'].n_unique()}")
    # 显示文字：汇总头寸数：`{len(positions_df):,}`
    print(f"Aggregated positions: {len(positions_df):,}")
    try:
        # 显示文字：股票特征（推导）：`{len(stock_features)}`
        print(f"Stock features (derived): {len(stock_features)}")
    except NameError:
        # 显示文字：股票特征（推导）：0
        print("Stock features (derived): 0")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. SEC 13F 申报文件提供机构股票持仓的结构化、机器可读视图。位于 `data/equities/positioning/13f_download.py` 的标准下载器遍历 EDGAR，写出规范化持仓文件；本笔记本通过 `load_institutional_holdings_13f()` 读取。
# 2. **余弦相似度的有效维度取决于各分量权重。** 本例为每只股票用十个数描述，每家管理机构对应一个数；超过三分之一的股票仅由一家机构持有。两只这样的股票只要由同一家机构持有，相似度便恰好为 1。因此有数百万股票对位于量表顶端，所谓“相似度最高的一对”只是从大量并列者中任意选取。提高最低持有机构数可以缓解这个问题，但即便两只股票各有五家机构持有，最高的一对相似度仍为 1，因为同一家机构占据了两项持仓的绝大部分。第 3 部分量化这两种现象；实际应养成的习惯，是对短向量的相似度同时报告集中度。
# 3. **拥挤度得分混合了两个因素，二者都可能改变排序。** 持有者数除以所有权 HHI，仅当各机构等权时才达到持有者数平方这一最大值。如果持股集中，得分会下降，三家等权持有便可能超过一家独大的四家持有。因此它并非仅按广度排名、遇到平局再看权重，其绝对值离开该机构范围也就失去意义。季度环比变化和集中度都只是描述性候选特征，预测价值仍须用时点一致的收益研究来检验。
# 4. **以 CIK 确定身份，以申报文件确定名称。** 手写名称如果与申报主体不一致，下游所有表格都会写错机构。本笔记本曾将一个 CIK 标成“Two Sigma Investments”，但该 CIK 的实际申报主体是 Two Sigma Securities，两者持仓簿不同。
# 5. 45 天的申报期限限制了实时用途；`timestamp` 记录的是样本内机构的完整快照何时可用。
#
# **与其他章节的联系**：
# - **第 23 章（知识图谱）**：用二部图进行图神经网络消息传递。
# - **第 11 章（机器学习流程）**：将特征与价格数据连接，训练横截面模型。
# - **第 12 章（梯度提升）**：将拥挤度与持仓变化用作树模型特征。
# - **第 24 章（自主智能体）**：使用自然语言查询机构持仓。
#
# **局限**：
# - 仅包含股票多头，不含空头或衍生品。
# - 管理资产规模须 >$100M（一亿美元），因此未覆盖较小的基金。
# - 保密处理豁免会使部分头寸不公开。
#
# **下一步**：第 23 章将这些持仓关系转化为结构化图表示，第 24 章则在智能体工作流程中使用同一批实体。
