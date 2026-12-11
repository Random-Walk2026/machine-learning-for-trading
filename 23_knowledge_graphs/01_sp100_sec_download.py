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
# <a id="sp-100-sec-filings-data-overview"></a>
#
# # 标普 100 成分公司的 SEC 申报文件：数据概览
#
# **第 23 章：面向金融人工智能的知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本加载已预先下载的标普 100 成分公司的 10-K 和 8-K 申报文件，查看将送入知识图谱构建流程的数据。
#
# **学习目标**：
# - 了解用于构建知识图谱的 SEC 申报数据的规模和结构
# - 检查文本摘录的质量，特别是涉及供应商的段落和事件描述
# - 核对各家公司在各年份的申报文件覆盖情况
#
# **对应书中内容**：第 23 章第 23.2 节（构建金融知识图谱）
#
# **数据下载**：申报数据可使用统一的 SEC 下载脚本获取：
# ```bash
# uv run python data/equities/fundamentals/filings_download.py --form 10-K --universe sp100 --years 2020-2025
# uv run python data/equities/fundamentals/filings_download.py --form 8-K --universe sp100 --years 2020-2025
# ```
# 关于如何从 SEC EDGAR 获取数据，详见第 4 章。
#
# **准备工作**：运行上面的 SEC 申报文件下载脚本，或使用数据包里预先准备好的 Parquet 文件（本例通过 `load_sec_filings` 加载）。

# %%
# 中文说明
# 预览供知识图谱流程使用的标普 100 成分公司 SEC 申报文件。
"""Preview S&P 100 SEC filings for the knowledge graph pipeline."""

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap

from data import load_sec_filings
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
MAX_DISPLAY = 10

# %% [markdown]
# <a id="input-contract"></a>
#
# ### 输入数据必须满足的条件
#
# 预先准备好的 Parquet 文件必须符合规定的申报数据结构；证券代码与申报受理编号组成的键必须唯一，申报表类型的标记须一致，元数据记录的文本长度必须准确。


# %%
def validate_filings(filings: pl.DataFrame, expected_form: str) -> None:
    # 中文说明
    # 如果预先准备的申报数据表不符合向读者约定的数据规范，就报错。
    """Fail when a staged filing table violates its reader-facing contract."""
    required = {
        "symbol",
        "cik",
        "form",
        "filing_date",
        "accession_no",
        "company_name",
        "year",
        "text",
        "text_length",
    }
    assert required <= set(filings.columns), f"Missing columns: {required - set(filings.columns)}"
    assert filings.filter(pl.any_horizontal(pl.col(list(required)).is_null())).is_empty()
    assert filings.select(pl.struct(["symbol", "accession_no"]).is_duplicated().sum()).item() == 0
    assert filings["form"].unique().to_list() == [expected_form]
    assert filings.filter(pl.col("year") != pl.col("filing_date").dt.year()).is_empty()
    assert filings.filter(pl.col("text").str.len_chars() != pl.col("text_length")).is_empty()


# %% [markdown]
# <a id="10-k-annual-reports"></a>
#
# ## 10-K 年度报告
#
# 年度报告中披露的供应商关系、风险因素和业务描述，是供应链知识图谱的输入资料。

# %%
filings_10k = load_sec_filings("10-K", universe="sp100")
validate_filings(filings_10k, "10-K")

# 显示文字：10-K 申报文件数：`{len(filings_10k):,}`
print(f"10-K filings: {len(filings_10k):,}")
print(f"Companies: {filings_10k['symbol'].n_unique()}")
if "year" in filings_10k.columns:
    # 显示文字：年份范围：`{filings_10k['year'].min()}` 至 `{filings_10k['year'].max()}`
    print(f"Year range: {filings_10k['year'].min()}-{filings_10k['year'].max()}")
# 显示文字：文本总量：`{filings_10k['text_length'].sum():,}` 个字符
print(f"Total text: {filings_10k['text_length'].sum():,} chars")
# 显示文字：每份申报文件的平均文本长度：`{filings_10k['text_length'].mean():,.0f}` 个字符
print(f"Avg text per filing: {filings_10k['text_length'].mean():,.0f} chars")

# %%
filings_10k.select(pl.exclude("text")).head(MAX_DISPLAY)

# %% [markdown]
# <a id="8-k-event-filings"></a>
#
# ## 8-K 重大事项报告
#
# 这类临时报告披露并购、管理层变动和重大协议等单项公司事件，可用于构建时序知识图谱。

# %%
filings_8k = load_sec_filings("8-K", universe="sp100")
validate_filings(filings_8k, "8-K")

# 显示文字：8-K 申报文件数：`{len(filings_8k):,}`
print(f"8-K filings: {len(filings_8k):,}")
print(f"Companies: {filings_8k['symbol'].n_unique()}")
# 显示文字：平均文本长度：`{filings_8k['text_length'].mean():,.0f}` 个字符
print(f"Avg text: {filings_8k['text_length'].mean():,.0f} chars")

filings_8k.select(pl.exclude("text")).head(MAX_DISPLAY)

# %% [markdown]
# <a id="coverage-matrix"></a>
#
# ## 覆盖矩阵
#
# 哪些公司在哪些年份有 10-K 申报文件？

# %%
if "year" in filings_10k.columns:
    coverage = (
        filings_10k.group_by("year")
        .agg(pl.col("symbol").n_unique().alias("companies"), pl.len().alias("filings"))
        .sort("year")
    )

# %% [markdown]
# <a id="filing-coverage"></a>
#
# ### 申报文件覆盖情况
#
# 图中每个单元格对应一家公司在某一年的记录。下面两个细节直接决定图能否读对；本笔记本在这次修订之前，两处都处理错了。
#
# **列必须按年份排序。** `pivot(on="year")` 返回的列沿用年份在数据表中出现的顺序，而在调用 `unique()` 后，这一顺序并不确定。本例得到的顺序是 2022、2024、2025、2020、2023、2021，而坐标轴标签却取自另一份按年份排好序的列表。结果是热力图的每一列都标错了年份，那家数据有缺口的公司也被标错了缺失年份。
#
# **行必须排到能看清缺口的位置。** 这个面板几乎完整。若按公司字母顺序排列，六百个单元格里只有几个缺失，看起来只是几粒难以找到的零散像素。按覆盖年数排序，就能将记录不全的公司放在最上方，直接从图中读出缺口。

# %%
if "year" in filings_10k.columns:
    years = sorted(filings_10k["year"].unique().to_list())
    presence_df = (
        filings_10k.select("symbol", "year")
        .unique()
        .with_columns(pl.lit(1).alias("present"))
        .pivot(index="symbol", on="year", values="present")
        .fill_null(0)
        # 列的次序由透视操作决定，不能凭原数据猜测；选列时明确指定各年份。
        .select("symbol", *[str(year) for year in years])
        .with_columns(pl.sum_horizontal([str(year) for year in years]).alias("years_present"))
        .sort(["years_present", "symbol"])
    )
    symbols = presence_df["symbol"].to_list()
    presence = presence_df.select([str(year) for year in years]).to_numpy()
    missing_company_years = int(presence.size - presence.sum())
    incomplete = presence_df.filter(pl.col("years_present") < len(years))
    # 显示文字：面板：`{len(symbols)}` 家公司 × `{len(years)}` 年 = `{presence.size}` 个单元格
    print(f"Panel: {len(symbols)} companies x {len(years)} years = {presence.size} cells")
    # 显示文字：缺失的公司－年份组合数：`{missing_company_years}`
    print(f"Missing company-years: {missing_company_years}")
    # 显示文字：存在缺口的公司及有记录的年数：`{dict(incomplete.select('symbol', 'years_present').iter_rows())}`
    print(f"Companies with a gap: {dict(incomplete.select('symbol', 'years_present').iter_rows())}")

    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    coverage_cmap = ListedColormap([COLORS["silver_muted"], COLORS["blue"]])
    ax.imshow(presence, aspect="auto", cmap=coverage_cmap, interpolation="nearest")
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years)
    y_positions = list(range(0, len(symbols), 10))
    ax.set_yticks(y_positions)
    ax.set_yticklabels([symbols[i] for i in y_positions], fontsize=7)
    # 显示文字：申报年份
    ax.set_xlabel("Filing year")
    # 显示文字：标普 100 成分公司，申报覆盖年份最少的排在前面
    ax.set_ylabel("S&P 100 company, fewest filing years first")
    # 显示文字：各公司逐年的 10-K 覆盖情况
    # 显示文字：深色单元格表示有申报文件，公司按所覆盖的年数排序
    add_message_title(
        ax,
        "10-K coverage by company and year",
        subtitle="Dark cells are present; companies sorted by how many years they cover",
    )
    # 显示文字：一幅纵向延伸的双色网格图。每一行代表一家标普 100 成分公司，每一列代表 2020 至 2025 年间的一个申报年份，深色表示有申报文件。面板几乎全是深色。各行按每家公司覆盖的年数排序，所以仅在最顶端第一行看得到浅色单元格：这家公司只有最后一年有记录，之前年份均缺失。
    show_with_alt(
        fig,
        "A tall two-colour grid, one row per S&P 100 company and one column per filing year "
        "from 2020 to 2025, with dark cells marking a filing present. Almost the entire "
        "panel is dark. The rows are ordered by how many years each company covers, so the "
        "only visible light cells are in the first row at the top, where a single company "
        "is missing every year but the last.",
    )

# %% [markdown]
# 单元格缺失只说明数据未覆盖该公司在该年的申报，不能据此判断原因。公司可能较晚才纳入指数，可能更换过申报主体标识，也可能是下载时遗漏了文件。单凭此面板无法区分这些情况，后续分析应保留这个缺口，不能用估算填出一份申报文件。

# %% [markdown]
# <a id="text-length-distribution"></a>
#
# ## 文本长度分布
#
# 比较 10-K 与 8-K 申报文件的文本摘录长度。10-K 中有较长的叙述性章节，涉及供应商和风险因素等内容；8-K 是针对具体事件的披露，通常较短。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
bins = np.linspace(
    0, max(filings_10k["text_length"].max(), filings_8k["text_length"].max()) + 500, 40
)
# 显示文字：10-K（`{len(filings_10k):,}` 份申报文件）
ax.hist(
    filings_10k["text_length"].to_numpy(),
    bins=bins,
    alpha=0.7,
    label=f"10-K ({len(filings_10k):,} filings)",
    color=COLORS["blue"],
)
# 显示文字：8-K（`{len(filings_8k):,}` 份申报文件）
ax.hist(
    filings_8k["text_length"].to_numpy(),
    bins=bins,
    alpha=0.7,
    label=f"8-K ({len(filings_8k):,} filings)",
    color=COLORS["amber"],
)
# 显示文字：文本长度（字符数）
ax.set_xlabel("Text Length (characters)")
# 显示文字：申报文件数
ax.set_ylabel("Number of Filings")
modal_10k_length = int(filings_10k["text_length"].mode()[0])
# 显示文字：按申报表类型比较摘录长度
# 显示文字：各长度区间的申报文件数；两种表格共用坐标轴
add_message_title(
    ax,
    "Excerpt length by filing form",
    subtitle="Counts of filings per length bin; both forms on one axis",
)
ax.legend()
# 显示文字：两幅叠在一起的直方图展示了摘录文本的字符数。10-K 的分布主要集中在靠右的一处高峰，其右侧另有一个较小的峰，其余位置几乎没有记录。8-K 的分布完全位于 10-K 主峰左侧，分散在多个较短的长度区间，没有集中在单一长度上。
show_with_alt(
    fig,
    "Two overlaid histograms of extracted text length in characters. The 10-K series is "
    "concentrated in one tall spike well to the right, with a smaller spike beyond it and "
    "almost nothing elsewhere. The 8-K series sits entirely to the left of the 10-K spike, "
    "spread across a range of shorter lengths rather than concentrated at one value.",
)

# %% [markdown]
# 10-K 分布中的尖峰来自下载时采用的固定摘录窗口，并非年度报告固有的特征。第 22 章的 `01_sec_filing_pipeline` 会对此展开分析。8-K 的长度分布较分散，因为各类事件披露的篇幅不同，而且 8-K 的提取规则保留开头部分，并未采用固定窗口。
#
# 因此，文本长度能用来诊断摘录流程，却不能衡量一份申报文件包含多少信息，也不能直接在这两种表格之间比较。

# %% [markdown]
# <a id="text-quality-check"></a>
#
# ## 文本质量检查
#
# 查看文本摘录，验证提取其中供应商相关表述的步骤是否有效。

# %%
sample = filings_10k.filter(pl.col("text_length") > 5000).head(3)
for row in sample.iter_rows(named=True):
    print(f"\n{'=' * 60}")
    print(f"{row['symbol']} ({row.get('year', 'N/A')}): {row['text_length']:,} chars")
    print(row["text"][:500] + "...")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 10-K 申报文件提供结构化的年度叙述，其中对供应商和风险因素的表述是构建供应链知识图谱的主要输入。
# 2. 8-K 记录具体事件。并购、管理层变动和重大协议等信息进入图谱的时序关系层。
# 3. 数据覆盖接近完整。仍有缺口的公司和年份应明确标出，并保留缺失状态。
# 4. 摘录采用固定窗口，所以文本长度适合用于诊断提取流程，不能直接衡量申报文件的信息量。
# 5. 透视操作会按数据给出的顺序返回各列。若用另一份排序过的列表给列命名，每列都可能标错，而热力图本身不会提示有错。选列时要明确指定列名。
#
# **下一步**：[`02_supply_chain_kg_construction`](02_supply_chain_kg_construction.ipynb) 使用本地大语言模型，从这些申报文件中提取供应链关系。

# %%
completion_record = {
    "filings_10k": filings_10k.height,
    "filings_8k": filings_8k.height,
    "companies_10k": filings_10k["symbol"].n_unique(),
    "companies_8k": filings_8k["symbol"].n_unique(),
    "year_min": filings_10k["year"].min(),
    "year_max": filings_10k["year"].max(),
    "missing_company_years": missing_company_years,
    "modal_10k_text_length": modal_10k_length,
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
