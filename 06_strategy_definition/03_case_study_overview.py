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
# <a id="case-study-overview-cross-strategy-summary"></a>
#
# # 案例研究概览：跨策略比较
#
# **《机器学习交易》第三版 · 第 6 章：策略研究框架**
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本把贯穿全书的 9 个案例放在一起比较。读者可以集中查阅以下信息：
#
# - **使用了哪些数据集**：资产类别、标的范围和时间区间。
# - **交易设定受到哪些约束**：成本模型、交易期限与可行性分析。
# - **如何评估**：向前滚动验证的配置与留出集使用规则。
# - **预测覆盖哪些时期**：训练、验证和留出期分别跨越哪些日历年份。
#
# **对应书中内容**：第 6 章第 6.3 和 6.5 节。
#
# **前置条件**：每个案例都应有一份 `config/setup.yaml`，定义交易设定、标的范围、评估规程和成本模型。

# %%
# 中文说明
# 案例研究概览：供第 6 章使用的跨策略汇总。
"""Case Study Overview: Cross-strategy summary for Chapter 6."""

from typing import Any

import matplotlib.pyplot as plt
import polars as pl
import yaml
from matplotlib.patches import Patch

from utils.paths import REPO_ROOT
from utils.style import COLORS, show_with_alt

# 采用 ML4T 为不同用途约定的配色，与 02_cv_foundations 中的交叉验证示意图一致：训练期用主色灰蓝，验证期用琥珀色突出，留出期用较淡的中性色。
TRAIN_C, VAL_C, HOLDOUT_C = COLORS["slate"], COLORS["amber"], COLORS["silver_muted"]

# %% tags=["parameters"]
# 正式运行的默认值；持续集成（CI）时由 Papermill 注入覆盖参数。
MAX_SYMBOLS = 0  # 0 = all

# %%
CASE_STUDIES_DIR = REPO_ROOT / "case_studies"

# %% [markdown]
# <a id="load-results"></a>
#
# ## 加载结果
#
# 每个案例的 `config/setup.yaml` 都定义了交易设定、标的范围、评估规程和成本模型。这里加载所有现有配置，并据此生成对照表。

# %%
# 用于显示的名称和涉及的章节：这是书籍结构的元数据，并非由某次运行产生的数据。
DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto Perps Funding",
    "nasdaq100_microstructure": "NASDAQ-100 Microstructure",
    "sp500_equity_option_analytics": "S&P 500 Equity+Options",
    "us_firm_characteristics": "US Firm Characteristics",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities Panel",
}

CHAPTER_TRACKS = {
    "etfs": "Ch6 to Ch21",
    "crypto_perps_funding": "Ch6 to Ch12",
    "nasdaq100_microstructure": "Ch6 to Ch12",
    "sp500_equity_option_analytics": "Ch6 to Ch21",
    "us_firm_characteristics": "Ch6 to Ch14",
    "fx_pairs": "Ch6 to Ch17",
    "cme_futures": "Ch6 to Ch17",
    "sp500_options": "Ch6 to Ch21",
    "us_equities_panel": "Ch6 to Ch14",
}


# %%
def _fmt_window(value: Any) -> Any:
    # 中文说明
    # 统一用于显示的评估窗口字符串格式。
    #
    # 少数配置（如 fx_pairs）使用 ISO-8601 的持续时间格式，例如 ``P5Y``／``P1Y``。去掉开头的 ``P`` 后，速查表中的 ``5Y``／``1Y`` 就能与其他配置直接使用的 ``8Y``／``6M`` 保持一致。
    """Normalize an evaluation-window string for display.

    A few configs (fx_pairs) write ISO-8601 durations like ``P5Y``/``P1Y``;
    strip the leading ``P`` so the quick-reference table reads uniformly
    (``5Y``/``1Y``) alongside the bare ``8Y``/``6M`` values used elsewhere.
    """
    if isinstance(value, str) and len(value) > 1 and value[0] in ("P", "p"):
        return value[1:]
    return value


def _normalize_setup_yaml(case_id: str, cfg: dict) -> dict:
    # 中文说明
    # 将 setup.yaml 的结构转换为本笔记本生成汇总和诊断信息所需的格式。
    """Convert setup.yaml structure to the summary/diagnostics format the notebook expects."""
    universe = cfg.get("universe", {})
    decision = cfg.get("decision", {})
    costs = cfg.get("costs", {})
    ev = cfg.get("evaluation", {})
    mapping = cfg.get("mapping", {})

    n_assets = universe.get("n_assets", 0) or universe.get("n_products", 0)
    if not n_assets:
        n_assets = len(universe.get("assets", universe.get("symbols", [])))

    # 决策频率：不同案例使用不同的键，例如 `cadence`、`entry_cadence`（sp500_options）或 `bar_frequency`（微观结构案例）。
    cadence = (
        decision.get("cadence")
        or decision.get("entry_cadence")
        or decision.get("bar_frequency")
        or ""
    )
    freq_map = {
        "monthly_month_end": "Daily",
        "8_hour_funding_aligned": "8-hourly",
        "daily_close": "Daily",
        "daily_ny_close": "Daily",
        "weekly_friday_close": "Weekly",
        "weekly_friday": "Weekly",
        "15_minute": "15-min",
        "15_min": "15-min",
    }
    data_freq = freq_map.get(cadence, cadence)

    holdout_start = ev.get("holdout_start", "")
    holdout_end = ev.get("holdout_end", "")

    return {
        "summary": {
            "asset_class": _infer_asset_class(case_id),
            "universe_size": n_assets,
            "data_frequency": data_freq,
            "decision_cadence": cadence.replace("_", " "),
            "cost_model": costs.get("class", "").title(),
        },
        # 成本配置块按原样保留。下文要讨论其中的价差估计；若把数字写死在正文里，即使配置后来发生变化，再次运行本笔记本也无法更新正文里的旧数字。
        "costs": costs,
        "diagnostics": {
            "train_size": _fmt_window(ev.get("train_size", "N/A")),
            "test_size": _fmt_window(ev.get("val_size", "N/A")),
            "n_splits": ev.get("n_splits", 0),
            "holdout_start": holdout_start,
            "holdout_end": holdout_end,
        },
        "techniques": {
            "setup_type": mapping.get("class", ""),
            "position_mapping": mapping.get("entry_logic", ""),
        },
    }


# %% [markdown]
# <a id="infer-asset-class"></a>
#
# ### 推断资产类别


# %%
def _infer_asset_class(case_id: str) -> str:
    # 中文说明
    # 根据案例 ID 推断资产类别。
    """Infer asset class from case study ID."""
    mapping = {
        "etfs": "Multi-Asset",
        "crypto_perps_funding": "Crypto",
        "nasdaq100_microstructure": "Equities",
        "sp500_equity_option_analytics": "Equities+Options",
        "us_firm_characteristics": "Equities",
        "fx_pairs": "FX",
        "cme_futures": "Futures",
        "sp500_options": "Options",
        "us_equities_panel": "Equities",
    }
    return mapping.get(case_id, "Unknown")


# %% [markdown]
# <a id="load-all-case-study-configs"></a>
#
# ### 加载全部案例的配置


# %%
def load_setup_results() -> dict[str, dict]:
    # 中文说明
    # 从所有案例中加载 config/setup.yaml。
    """Load config/setup.yaml from all case studies."""
    results = {}
    for case_dir in sorted(CASE_STUDIES_DIR.iterdir()):
        if case_dir.name.startswith("_") or not case_dir.is_dir():
            continue
        setup_path = case_dir / "config" / "setup.yaml"
        if not setup_path.exists():
            continue
        cfg = yaml.safe_load(setup_path.read_text())
        results[case_dir.name] = _normalize_setup_yaml(case_dir.name, cfg)
    return results


# %%
all_results = load_setup_results()
# 显示文字：已加载 `{len(all_results)}` / `{len(DISPLAY_NAMES)}` 个案例的结果
print(f"Loaded results for {len(all_results)}/{len(DISPLAY_NAMES)} case studies")

if len(all_results) < len(DISPLAY_NAMES):
    missing = set(DISPLAY_NAMES) - set(all_results)
    print(f"Missing: {', '.join(sorted(missing))}")

# %% [markdown]
# <a id="helper-window-conversion"></a>
#
# ## 辅助函数：换算窗口长度


# %%
def _window_to_years(value: Any) -> float | None:
    # 中文说明
    # 将窗口规格换算为年数。
    #
    # 支持以数值给出的交易天数，也支持 6M、2Q、10D、26W、1Y 这类字符串。
    """Convert window spec to years.

    Supports numeric trading days or strings like 6M, 2Q, 10D, 26W, 1Y.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) / 252.0
    if isinstance(value, str):
        s = value.strip().upper()
        if s.startswith("P"):  # 部分配置使用 ISO 8601 规定的持续时间前缀。
            s = s[1:]
        try:
            if s.endswith("Y"):
                return float(s[:-1])
            if s.endswith("Q"):
                return float(s[:-1]) * 0.25
            if s.endswith("M"):
                return float(s[:-1]) / 12.0
            if s.endswith("W"):
                return float(s[:-1]) / 52.0
            if s.endswith("D"):
                return float(s[:-1]) / 252.0
        except ValueError:
            return None
    return None


# %% [markdown]
# ---
#
# <a id="1-case-study-inventory"></a>
#
# ## 1. 案例清单
#
# 本书的 9 个案例跨越不同资产类别、数据频率和投资期限。对照这些案例，可以看到同一套 ML4T 工作流程如何适应不同的交易环境。

# %%
overview_rows = []
for case_id, r in all_results.items():
    s = r.get("summary", {})
    overview_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Asset Class": s.get("asset_class", ""),
            "Universe": s.get("universe_size", 0),
            "Data Freq": s.get("data_frequency", ""),
            "Decision": s.get("decision_cadence", ""),
            "Cost Model": s.get("cost_model", ""),
        }
    )

overview_df = pl.DataFrame(overview_rows)
overview_df

# %% [markdown]
# **读表提示**：
#
# - 标的数量差异很大：从加密资产的 19 个、外汇的 20 个，到数百个以内的 ETF（100 只）和纳斯达克 100 案例（114 只），再到两个标普 500 期权相关组合（约 600–630 只）。美股面板则达数千只标的：美国公司特征案例约 2,500 只，美国股票面板为 3,199 只。如此大的跨度会改变横截面信号的构建方式。
# - 数据频率从 15 分钟行情柱（纳斯达克 100 案例）跨越至周度（CME 期货和标普 500 案例）。
# - 成本模型分为“影响显著”（7 个案例）和“起主导作用”（2 个案例）两类。在成本起主导作用的市场中，信号必须格外强才有交易价值。

# %% [markdown]
# <a id="asset-class-distribution"></a>
#
# ### 资产类别分布

# %%
asset_counts: dict[str, int] = {}
for r in all_results.values():
    ac = r.get("summary", {}).get("asset_class", "Unknown")
    asset_counts[ac] = asset_counts.get(ac, 0) + 1

asset_df = pl.DataFrame(
    [
        {"Asset Class": ac, "Count": count}
        for ac, count in sorted(asset_counts.items(), key=lambda x: -x[1])
    ]
)
asset_df

# %% [markdown]
# **读表提示**：
#
# - 股票占比最高（3 个纯股票案例，加上 1 个混合案例），反映了股票在机器学习交易研究中的重要性。
# - “股票＋期权”是混合案例：用期权数据提取特征，以股票作为交易标的。
# - 每个非纯股票资产类别（加密资产、外汇、期货、期权、多资产）各有一项专门的案例，用于展示该市场特有的运行机制。

# %% [markdown]
# ---
#
# <a id="2-evaluation-protocol-summary"></a>
#
# ## 2. 评估规程汇总
#
# 每个案例都定义了自己的向前滚动评估规程，关键参数包括：
#
# - **训练窗口**：用于拟合模型的历史数据长度。
# - **测试窗口**：每个验证折持续的时间。
# - **留出期**：专门保留、最后才用于确认结论的数据区间。

# %%
protocol_rows = []
for case_id, r in all_results.items():
    d = r.get("diagnostics", {})
    ho_s = d.get("holdout_start", "?")
    ho_e = d.get("holdout_end", "?")
    protocol_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Train": d.get("train_size", "N/A"),
            "Test": d.get("test_size", "N/A"),
            "Folds": d.get("n_splits", 0),
            "Holdout": f"{ho_s}-{ho_e}",
        }
    )

protocol_df = pl.DataFrame(protocol_rows)
protocol_df

# %% [markdown]
# **读表提示**：
#
# - 训练窗口从微观结构案例的 6 个月（6M）到公司特征案例的 10 年（10Y）不等。窗口长短既取决于有多少数据，也取决于研究者对平稳性作了什么假设。
# - 验证折数从 2 折（历史较短的加密资产、微观结构和期权案例）到 16 折（美国股票案例）不等。
# - 所有案例都单独保留一段留出期，这项研究纪律必须坚持。

# %% [markdown]
# ---
#
# <a id="3-cost-model-and-horizon-feasibility"></a>
#
# ## 3. 成本模型与交易期限的可行性
#
# 交易成本限制了哪些交易期限切实可行。本节汇总各案例设定笔记本中有关成本与期限的分析。
#
# <a id="cost-model-classes"></a>
#
# ### 成本模型分类
#
# | 类别 | 含义 | 对策略的影响 |
# |---|---|---|
# | **成本起主导作用（Dominant）** | 成本是首要因素，微弱的收益优势与买卖价差接近。 | 只有非常强的可预测性才有交易价值，成本主导策略是否可行。 |
# | **成本影响显著（Material）** | 成本会影响盈利，但并未从根本上排除交易机会。 | 选择持有期限时，需要权衡信号的衰减速度与策略必须跨过的成本门槛。 |
#
# 在**成本起主导作用**的环境中（纳斯达克 100 市场微观结构、标普 500 期权），需要异常强的信号才能克服交易摩擦。

# %%
cost_rows = []
for case_id, r in all_results.items():
    s = r.get("summary", {})
    cost_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Cost Class": s.get("cost_model", ""),
            "Decision Cadence": s.get("decision_cadence", ""),
        }
    )

cost_df = pl.DataFrame(cost_rows)
cost_df

# %% [markdown]
# 仅凭成本类别无法判断具体的交易摩擦。每份 `setup.yaml` 都列出该案例的成本组成，并采用相应市场的报价单位，如单边交易的基点数、最小价格变动单位的个数，或期权权利金的百分比。要比较成本条件处于两个极端的案例，同时避免正文中的数字随配置变更而过时，唯一的办法是直接打印两份配置中声明的成本块。


# %%
def print_costs(block: dict, indent: int = 2) -> None:
    # 中文说明
    # 打印配置中声明的成本块，每行一项，并用缩进表示嵌套关系。
    """Print a declared cost block, one entry per line, nesting by indent."""
    for key, value in block.items():
        if isinstance(value, dict):
            print(f"{' ' * indent}{key}:")
            print_costs(value, indent + 2)
        else:
            print(f"{' ' * indent}{key}: {value}")


for case_id in ("fx_pairs", "sp500_options"):
    # 显示文字：`{DISPLAY_NAMES[case_id]}` —— config/setup.yaml 中声明的成本：
    print(f"{DISPLAY_NAMES[case_id]} - costs declared in config/setup.yaml:")
    print_costs(all_results[case_id]["costs"])
    print()

# %% [markdown]
# **读表提示**：
#
# - 九项案例中，外汇的报价价差最窄，单边只有个位数个基点；主要货币对的价差又比交叉盘更窄。正因如此，案例才可以按日做决策。
# - 期权价差按期权自身权利金的比例报价，并非以名义本金为分母。按上面打印出来的比例，交易成本就是约束该策略能否成立的关键条件。
# - 选择期限时要与成本相匹配：成本越高，策略往往越需要延长持有期。

# %% [markdown]
# ---
#
# <a id="4-prediction-coverage-across-case-studies"></a>
#
# ## 4. 各案例的预测覆盖时段
#
# 下图按日历年份展示全部 9 项案例的数据跨度，并区分训练、验证和留出三个阶段。

# %% [markdown]
# <a id="compute-coverage"></a>
#
# ### 计算覆盖时段


# %%
def compute_coverage(results: dict[str, dict]) -> list[dict]:
    # 中文说明
    # 根据结果 JSON 数据计算各预测覆盖时段。
    """Compute prediction coverage spans from results JSON data."""
    coverage_data = []

    for case_id, r in results.items():
        d = r.get("diagnostics", {})

        holdout_start = d.get("holdout_start")
        holdout_end = d.get("holdout_end")
        try:
            holdout_start_year = int(str(holdout_start)[:4]) if holdout_start else None
            holdout_end_year = int(str(holdout_end)[:4]) if holdout_end else None
        except (ValueError, TypeError):
            continue

        if holdout_start_year is None or holdout_end_year is None:
            continue

        n_splits = d.get("n_splits", 5)
        test_size = d.get("test_size", "1Y")

        test_years = _window_to_years(test_size)
        if test_years is None:
            test_years = 1.0

        val_span = n_splits * test_years
        val_start_year = holdout_start_year - val_span

        # 训练期起点比验证期起点提前一个训练窗口的长度。
        train_size = d.get("train_size", "1Y")
        train_years = _window_to_years(train_size)
        if train_years is None:
            train_years = 1.0
        data_start_year = val_start_year - train_years

        coverage_data.append(
            {
                "id": case_id,
                "name": DISPLAY_NAMES.get(case_id, case_id),
                "data_start": data_start_year,
                "val_start": val_start_year,
                "holdout_start": holdout_start_year,
                "holdout_end": holdout_end_year,
            }
        )

    coverage_data.sort(key=lambda x: (x["data_start"], x["name"]))
    return coverage_data


# %%
case_studies_coverage = compute_coverage(all_results)

# %% [markdown]
# <a id="coverage-figure"></a>
#
# ### 覆盖时段图


# %%
def plot_coverage(coverage_data):
    # 中文说明
    # 使用横向堆叠条形图绘制预测覆盖时段。
    """Plot prediction coverage spans as horizontal stacked bars."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bar_height = 0.65

    for i, cs in enumerate(coverage_data):
        y = len(coverage_data) - 1 - i

        ax.barh(
            y,
            cs["val_start"] - cs["data_start"],
            left=cs["data_start"],
            height=bar_height,
            color=TRAIN_C,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.barh(
            y,
            cs["holdout_start"] - cs["val_start"],
            left=cs["val_start"],
            height=bar_height,
            color=VAL_C,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.barh(
            y,
            cs["holdout_end"] - cs["holdout_start"] + 1,
            left=cs["holdout_start"],
            height=bar_height,
            color=HOLDOUT_C,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_yticks(range(len(coverage_data)))
    ax.set_yticklabels([cs["name"] for cs in reversed(coverage_data)])
    ax.set_ylim(-0.7, len(coverage_data) - 0.3)

    min_year = min(cs["data_start"] for cs in coverage_data) - 2
    max_year = max(cs["holdout_end"] for cs in coverage_data) + 2
    ax.set_xlim(min_year, max_year)
    # 显示文字：年份
    ax.set_xlabel("Year")
    ax.tick_params(left=False)

    legend_elements = [
        Patch(facecolor=TRAIN_C, label="Training"),
        Patch(facecolor=VAL_C, label="Validation"),
        Patch(facecolor=HOLDOUT_C, label="Holdout (set aside)"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
        fancybox=False,
        edgecolor="gray",
    )
    # 显示文字：各案例的预测覆盖时段
    ax.set_title("Prediction Coverage Across Case Studies")
    # 显示文字：所有案例共用一条年份轴，每项案例对应一个横条。每个横条从左到右依次划分为灰蓝色的训练期、琥珀色的验证期和浅色的留出期。两端都没有对齐：不同案例的起点从 1990 年到 2020 年不等，终点从 2017 年到 2026 年不等。有四个案例在同一时点结束；覆盖时间最短的纳斯达克 100 市场微观结构案例则只占很窄的一段。
    show_with_alt(
        fig,
        "One horizontal bar per case study on a shared year axis, each bar split into "
        "a slate training span, an amber validation span and a pale holdout span in "
        "that order. Both edges are ragged: the bars begin anywhere from 1990 to 2020 "
        "and end anywhere from 2017 to 2026, with four of them reaching the same right "
        "edge while the shortest, NASDAQ-100 microstructure, is a sliver beside them.",
    )


# %%
if case_studies_coverage:
    plot_coverage(case_studies_coverage)
else:
    # 显示文字：没有可用的覆盖时段数据。请先运行用于设定案例的笔记本。
    print("No coverage data available. Run setup notebooks first.")

# %% [markdown]
# <a id="coverage-statistics-computed"></a>
#
# ### 覆盖时段统计（根据配置计算）

# %%
if case_studies_coverage:
    earliest_start = min(cs["data_start"] for cs in case_studies_coverage)
    latest_end = max(cs["holdout_end"] for cs in case_studies_coverage)
    max_span = latest_end - earliest_start

    longest_val = max(cs["holdout_start"] - cs["val_start"] for cs in case_studies_coverage)
    shortest_val = min(cs["holdout_start"] - cs["val_start"] for cs in case_studies_coverage)

    holdout_lengths = [cs["holdout_end"] - cs["holdout_start"] + 1 for cs in case_studies_coverage]
    max_holdout = max(holdout_lengths)
    min_holdout = min(holdout_lengths)

    recent_datasets = [cs["name"] for cs in case_studies_coverage if cs["data_start"] >= 2020]
    long_datasets = [cs["name"] for cs in case_studies_coverage if cs["data_start"] <= 1995]

    # 显示文字：覆盖期从 `{int(earliest_start)}` 年至 `{int(latest_end)}` 年，共 `{int(max_span)}` 年
    print(f"Coverage spans {int(earliest_start)} to {int(latest_end)} ({int(max_span)} years)")
    # 显示文字：验证期：`{shortest_val:.0f}` 至 `{longest_val:.0f}` 年
    print(f"Validation periods: {shortest_val:.0f} to {longest_val:.0f} years")
    # 显示文字：留出期：`{min_holdout}` 至 `{max_holdout}` 年
    print(f"Holdout periods: {min_holdout} to {max_holdout} years")
    # 显示文字：较近期的数据集（2020 年及以后）：`{(', '.join(recent_datasets) if recent_datasets else 'None')}`
    print(f"Recent datasets (2020+): {', '.join(recent_datasets) if recent_datasets else 'None'}")
    # 显示文字：历史较长的数据集（早于 1995 年）：`{(', '.join(long_datasets) if long_datasets else 'None')}`
    print(
        f"Long-history datasets (pre-1995): {', '.join(long_datasets) if long_datasets else 'None'}"
    )

# %% [markdown]
# **解读**（根据各案例的评估规程还原）：
#
# 图中的跨度由各自的向前滚动规程推导出来，涉及留出期、折数、训练窗口与测试窗口，并非原始数据的实际可得日期。可以从中看到：
#
# - **历史最长的案例**（美国股票、公司特征）可提供较充分的验证，但也可能跨越市场状态转换，影响平稳性。
# - **较近期的数据集**（加密资产、市场微观结构）限制了向前滚动验证的深度，但更能反映当前市场条件。
# - **留出期的差异**取决于数据可得性。例如，期权数据止于 2021 年，留出期只能设为 1 年，其他案例则可设为 2 年。

# %% [markdown]
# ---
#
# <a id="5-quick-reference-table"></a>
#
# ## 5. 速查表
#
# 下表把关键信息集中在一起，便于读者研究书中任何一个案例时快速查阅。

# %%
reference_rows = []
for case_id, r in all_results.items():
    s = r.get("summary", {})
    d = r.get("diagnostics", {})

    ho_s = d.get("holdout_start", "?")
    ho_e = d.get("holdout_end", "?")

    reference_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Asset": s.get("asset_class", ""),
            "N": s.get("universe_size", 0),
            "Freq": s.get("data_frequency", ""),
            "Cost": s.get("cost_model", "")[:3],
            "Train": d.get("train_size", "N/A"),
            "Folds": d.get("n_splits", 0),
            "Holdout": f"{ho_s}-{ho_e}",
            "Track": CHAPTER_TRACKS.get(case_id, ""),
        }
    )

reference_df = pl.DataFrame(reference_rows)
reference_df

# %% [markdown]
# **读表提示**：
#
# - “Track”（章节路径）列给出使用该案例的各个章节，方便读者沿着同一份数据集读下去。
# - 成本起主导作用的案例（纳斯达克 100、期权）涉及的章节较少，反映了它们专门展示特定问题的教学用途。
# - 成本影响显著的案例则一直延伸到后面的章节（第 14、17、21 章）。

# %% [markdown]
# <a id="column-descriptions"></a>
#
# ### 列名说明
#
# | 列名 | 说明 |
# |---|---|
# | **N** | 标的范围大小，即可交易资产个数 |
# | **Freq** | 数据的原始频率 |
# | **Cost** | 成本模型分类：Dom = 成本起主导作用（Dominant），Mat = 成本影响显著（Material） |
# | **Train** | 训练窗口的长度 |
# | **Folds** | 向前滚动验证的折数 |
# | **Holdout** | 留出期的年数 |
# | **Track** | 该案例依次出现在哪些章节 |

# %% [markdown]
# ---
#
# <a id="6-setup-techniques-summary"></a>
#
# ## 6. 交易设定方法汇总
#
# 下面列出各案例如何把信号映射为持仓：

# %%
technique_rows = []
for case_id, r in all_results.items():
    t = r.get("techniques", {})
    technique_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Setup Type": t.get("setup_type", ""),
            "Position Mapping": t.get("position_mapping", ""),
        }
    )

technique_df = pl.DataFrame(technique_rows)
technique_df

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **刻意选择多样化的案例**：9 项案例涵盖股票、加密资产、外汇、期货、期权和多资产 ETF，展示了 ML4T 工作流程如何适应不同市场。
#
# 2. **成本模型很重要**：成本是起主导作用，还是仅有显著影响，会决定哪些持有期限可行。微观结构策略与期权策略面临的成本起主导作用，只有异常强的信号才有机会覆盖这些成本。
#
# 3. **评估规程因案例而异**：训练窗口短至 6 个月（微观结构），长至 10 年（公司特征），反映了数据可得性及平稳性假设的差异。
#
# 4. **遵守留出集纪律**：每个案例都专门留出一段数据，开发过程中的决策绝不使用它。要如实估计策略表现，这项纪律至关重要。
#
# 5. **覆盖时间并不相同**：历史深度既有较新的数据（加密资产从 2020 年起），也有跨越数十年的数据（美国股票从 1990 年起）。这种差异会影响向前滚动估计的可靠性。
#
# **下一步**：各案例的设定笔记本（`case_studies/*/01_feasibility_analysis.py`）详细说明相应的交易设定和评估规程。
