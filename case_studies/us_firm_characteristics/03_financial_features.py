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
# <a id="us-firm-characteristics-feature-engineering"></a>
#
# # 美国公司特征：特征工程
#
# 本笔记本为横截面因子研究构建模型矩阵。输入是 Chen–Pelger–Zhu 发布的公司特征面板，其中数据已经过横截面排名转换。输出 `features/financial.parquet`，按持续有效的匿名公司标识建立键，与 `02_labels` 的标签采用同一标识。
#
# 因为特征已排名，这里不拟合参数，也不回看历史。所有新增列均只使用*同一行*的其他列。因此 D 节的时间约束既严格又容易演示：不使用留出期重建面板，仍能精确复现此前的每一个数值，D.3 节以断言核实。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 阅读特征登记清单，了解各类特征预期携带什么信息、何时可知。
# - 区分供应方的更新惯例与笔记本自行计算的窗口，限定审计真正能覆盖的事项。
# - 构造综合指标与交互项，无需拟合任何变换。
# - 通过重建和逐值对照来验证时间约束。
# - 生成带键的产物和供下游读取的配套摘要文件。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 8 章第 8.4 节（背景特征与缓慢变化的特征）。
#
# | | |
# |---|---|
# | 前置条件 | [`02_labels`](02_labels.ipynb) 提供标签面板及公司标识 |
# | 读取 | `load_firm_characteristics()`；`labels/fwd_ret_1m.parquet` 仅用于核对键 |
# | 写入 | `features/financial.parquet` + `financial.parquet.digest.json` |
# | 下游读取 | [`04_evaluation`](04_evaluation.ipynb)，以及后续建模阶段 |
#
# 特征*筛查*由 `04_evaluation` 负责，包括信息系数、HAC 不确定性估计与假发现控制。它在相关性之外，还考虑月度重叠校正后的不确定性、向前滚动各折的方向稳定性，以及同时检验了多少特征，再逐项决定去留。若在构造阶段附带计算一个简单相关系数，将缺少这三项依据。

# %%
# 中文说明
# 美国公司特征：特征工程。
"""US Firm Characteristics: Feature Engineering."""

from datetime import date

import polars as pl
import yaml

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.feature_engineering import (
    assert_values_agree,
    families_from_config,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_firm_characteristics
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("us_firm_characteristics")
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 正式运行将两个日期都设为 `None`，从 `setup.yaml` 取窗口；持续集成测试会覆盖日期以缩短窗口。不限制公司数，因为下列各族均依赖横截面，限制公司数会改变排名本身。

# %% tags=["parameters"]
START_DATE = None
END_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 窗口、特征清单、标签名及留出期边界在 `config/setup.yaml` 声明，在此绑定。若在笔记本内再次硬编码窗口，清单、预热检查及时点图可能各自使用不同值。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FAMILIES = families_from_config(setup)
WINDOW = setup["features"]["window"]
PRIMARY_LABEL = setup["labels"]["primary"]
HOLDOUT_START = date.fromisoformat(str(setup["evaluation"]["holdout_start"]))
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]

WINDOW_START = date.fromisoformat(START_DATE) if START_DATE else WINDOW["start"]
WINDOW_END = date.fromisoformat(END_DATE) if END_DATE else WINDOW["end"]

# 面板的键，以及所有日期内统计所用的分区。
ENTITY = "symbol"
PANEL_KEY = ["symbol", "timestamp"]

# F5 中两项特征的排名若一致到这个程度，就视为提供同一份证据。阈值仅帮助阅读树状图，不会在这里或其他地方按此阈值剔除特征。`04_evaluation` 将根据自己的相关矩阵决定去留。
REDUNDANCY_CUT = 0.7

# 下表均需完整阅读。Polars 默认显示十行，并将单元格字符串截至 32 个字符，这会隐藏清单中的三个族，并截断最长的失效情形，因此按清单的实际内容设定两项显示上限。
WIDEST_REGISTER_CELL = max(len(str(v)) for row in register_frame(FAMILIES).iter_rows() for v in row)
pl.Config.set_tbl_rows(max(50, len(FAMILIES)))
pl.Config.set_fmt_str_lengths(WIDEST_REGISTER_CELL)

# 显示文字：特征窗口：`{WINDOW_START}` 至 `{WINDOW_END}`，首尾月份均包含在内。
print(f"Feature window: {WINDOW_START} to {WINDOW_END}, both months included.")
# 显示文字：登记清单有 `{len(FAMILIES)}` 个族，完整规定矩阵可以包含的内容。
print(f"Register: {len(FAMILIES)} families - the whole of what the matrix may contain.")
# 显示文字：主标签：`{PRIMARY_LABEL}`，即 E 节核对键所用的一个月远期收益。
print(f"Primary label: {PRIMARY_LABEL}, the one-month forward return Section E keys against.")
# 显示文字：留出期：从 `{HOLDOUT_START}` 起。纳入产物，并参与 D 节与 E 节的完整性检查。
print(f"Holdout: {HOLDOUT_START} onward. In the artifact, and in D and E's integrity checks.")
# 显示文字：供读者对特征集形成判断的 F 节只读取留出期之前的行。
print("  Section F, where a reader forms a view of the feature set, reads only what precedes it.")
# 显示文字：每年决策日期数：`{PERIODS_PER_YEAR}`，决定 F6 中滞后轴的最大范围。
print(f"Decision dates per year: {PERIODS_PER_YEAR}, which is how far F6 runs its lag axis.")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 研究假设认为哪些信息有效
#
# 横截面论点由六部分构成：在每月发布数据所覆盖的数千家公司中，相对基本面便宜、盈利较强、资产扩张较谨慎以及已有价格趋势的公司，随后收益预期较高；再结合风险和流动性状态，判断这些排序中有多少具有可交易性。
#
# 下方清单在 `config/setup.yaml::features.families` 声明，理由与标签名和留出边界一样：它定义了特征集本身。若只在本笔记本中陈述，测试、后续阶段或想弄清两次运行间变了什么的人就无法读取这项声明。
#
# 清单分两部分。第一部分说明每个族**何时**可知，决定特征能否使用；第二部分说明**为何**可能有信息，是后续流程要检验的内容。
#
# 本面板按月，因此一根**价格柱**等于一个月。回看 12 根柱表示一年窗口；滞后 6 根柱表示从数值对应的时期到允许读取它的决策之间须间隔六个月。两列中，`lag` 决定是否前视，有明确来源：原发布说明载明了更新惯例，以十二月为财年末的年度变量在六月底公布。`lookback` 的依据较少，发布方没有给出逐项估计窗口。特征名称若指明窗口，则采用它（例如 `r36_13` 回看 36 个月前至 13 个月前）；其余记为供应方一个观测的跨度。B 节说明相关影响，D 节仅审计本笔记本能验证的事项。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame", "representation"]
)

# %% [markdown]
# 第二部分就是经济论点。`driver hypothesis` 描述该族对随后收益预期提供何种信息，`failure mode` 描述该论点最可能如何失效。两者在测量前就写下，使下游发现无信号时有明确的替代解释可供权衡。

# %%
register_frame(FAMILIES).select(["family", "driver hypothesis", "failure mode"])

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观察性
#
# `load_firm_characteristics(split="all")` 返回发布面板，每个公司–月份一行，包含 46 项特征、实现收益及作者的划分标签。这里仅读取面板键与 46 项特征，不使用 `ret`；标签面板由 `02_labels` 构建，若在此读取实际收益，就会把结果混入特征矩阵。
#
# **公司标识是关键输入，需要从发布数据恢复。** 发布方提供三个三维数组区块，维度依次为日期、公司、特征。每个区块内部的公司轴固定，轴上位置 *j* 在每个日期均指同一公司。`symbol` 保存此位置，并因区块之间没有公开映射而设置区块偏移；`02_labels` 的标签也按此键索引。
#
# 行在当月横截面中的位置不能用作公司身份。某公司仅在收益存在的月份出现，将数组展平后各月行数不同，公司进出时位置也会重新编号。若用此位置建键，表面像标识符，实际却无法匹配标签，而且未必报错；因此 E 节要断言与标签面板的连接结果。
#
# **发布时已排名的面板，其可观察性意味着什么？** 供应方在发布前按自己的窗口与披露惯例构造各特征，并仅发布完整样本。这对 D 节形成两项限制：滚动窗口起始处的空值已在上游删除，无法据本面板证实清单中的窗口；原始发布列没有空值，因此无需另加缺失策略。E 节会显式检查后一项。

# %%
firm_chars = load_firm_characteristics(split="all").with_columns(pl.col("timestamp").cast(pl.Date))
firm_chars = firm_chars.filter(
    pl.col("timestamp").is_between(pl.lit(WINDOW_START), pl.lit(WINDOW_END))
)

CONSUMED = ["timestamp", "symbol", "ret", "split"]
RELEASED = [c for c in firm_chars.columns if c not in CONSUMED]

# 显示文字：已载入 `{len(firm_chars):,}` 个公司–月份，覆盖 `{firm_chars['timestamp'].n_unique()}` 个月
print(f"Loaded {len(firm_chars):,} firm-months over {firm_chars['timestamp'].n_unique()} months")
# 显示文字：时期：`{firm_chars['timestamp'].min()}` 至 `{firm_chars['timestamp'].max()}`
print(f"Period {firm_chars['timestamp'].min()} to {firm_chars['timestamp'].max()}")
# 显示文字：持续有效的匿名公司标识数：`{firm_chars['symbol'].n_unique():,}`
print(f"Persistent anonymous firms: {firm_chars['symbol'].n_unique():,}")
# 显示文字：使用的原始发布特征数：`{len(RELEASED)}`
print(f"Released characteristics consumed: {len(RELEASED)}")

# %% [markdown]
# <a id="what-the-released-panel-actually-contains"></a>
#
# ### 原始发布面板实际包含什么
#
# 下表列出全部输入，发布的每项特征按声明的匹配模式归入对应特征族。名称采用供应方缩写，有几项稍后将单独使用，值得先弄清含义。
#
# `BEME` 是股权账面价值与股权市值之比，即经典的便宜程度指标。当市场给公司的估值低于账面所记录的价值时，比率较高。`CF2P` 是现金流与价格之比，`E2P` 是盈利与价格之比，从两种会计项目看同一问题。`PROF` 是毛盈利能力，`ROE` 是净资产收益率，均衡量企业凭所持资源赚了多少。`LME` 是滞后股权市值，即上月市值，用于衡量规模。`IdioVol` 是公司收益中市场暴露无法解释部分的波动率。`r12_2` 是十二个月前到两个月前的累计收益，`r12_7` 是十二个月前到七个月前的累计收益；两者从不同窗口刻画约一年范围内的动量，并都跳过最近一个倾向于反转的月份。

# %%
MEMBERS = {family.name: [c for c in RELEASED if family.matches(c)] for family in FAMILIES}

pl.DataFrame(
    [
        {"family": name, "n": len(columns), "the release's names": ", ".join(sorted(columns))}
        for name, columns in MEMBERS.items()
        if columns
    ]
)

# %% [markdown]
# <a id="c-feature-construction"></a>
#
# ## C. 特征构造
#
# 以下分三小节，均不拟合参数，也不使用其他行。

# %% [markdown]
# <a id="c1-the-released-characteristics-carried-through-unchanged"></a>
#
# ### C.1 原样传递发布的特征
#
# 46 项原始特征已按横截面排名映射到登记清单 `representation` 记录的对称区间，E 节会打印实际范围。这里直接保留它们。重新排名是在已完成的横截面变换之上再做一次，而在有界排名上计算滚动 z 分数描述的是排名本身，并非公司的原始属性。

# %%
features = firm_chars.select(PANEL_KEY + RELEASED)
# 显示文字：原样传递的原始特征数：`{len(RELEASED)}`
print(f"Released characteristics carried through: {len(RELEASED)}")

# %% [markdown]
# <a id="c2-within-family-and-cross-family-composites"></a>
#
# ### C.2 族内与跨族综合指标
#
# 构造七个等权均值：每个会计特征族一个，两个 12 个月动量特征的均值一个，另有三对跨族均值。平均排名可抵消特征特有的噪声，同时保留成员的尺度，便于与组成列比较。
#
# 各行按实际非空成员数作分母，只有全部成员为空时综合值才为空。由于本次发布是完整面板，两种分母没有区别。这样写是为了将来面对不完整数据时，仍能根据实际已发布的成员生成同样定义的综合指标。


# %%
def family_mean(df: pl.DataFrame, columns: list[str], alias: str) -> pl.DataFrame:
    # 中文说明
    # 逐行对各*列*求均值，除以本行非空成员数。
    """Row-wise mean over *columns*, dividing by the per-row non-null count."""
    present = [c for c in columns if c in df.columns]
    total = pl.sum_horizontal(pl.col(c) for c in present)
    count = pl.sum_horizontal(pl.col(c).is_not_null().cast(pl.Int32) for c in present)
    return df.with_columns(
        pl.when(count > 0).then(total / count).otherwise(None).alias(alias),
    )


# %%
MOMENTUM_12M = [c for c in ("r12_2", "r12_7") if c in RELEASED]

features = family_mean(features, MEMBERS["value"], "composite_value")
features = family_mean(features, MEMBERS["quality"], "composite_quality")
features = family_mean(features, MEMBERS["investment"], "composite_investment")
features = family_mean(features, MOMENTUM_12M, "composite_momentum")

features = features.with_columns(
    ((pl.col("composite_value") + pl.col("composite_quality")) / 2).alias(
        "composite_value_quality"
    ),
    ((pl.col("composite_value") + pl.col("composite_momentum")) / 2).alias(
        "composite_value_momentum"
    ),
    ((pl.col("composite_quality") + pl.col("composite_momentum")) / 2).alias(
        "composite_quality_momentum"
    ),
)

COMPOSITES = [c for c in features.columns if c.startswith("composite_")]
print(f"Composites: {len(COMPOSITES)} - {', '.join(COMPOSITES)}")

# %% [markdown]
# <a id="c3-interactions"></a>
#
# ### C.3 交互项
#
# 构造四个两两排名乘积，用于刻画条件性关系：例如公司同时盈利良好时，低估值可能更有价值；高特质波动率下，动量的解读也不同。由于各排名以零为中心，乘积表示两者是否*一致*：同侧为正，异侧为负；两边同处极端时都会得到较大正值，这正是清单所记的失效情形。

# %%
features = features.with_columns(
    (pl.col("BEME") * pl.col("PROF")).alias("interaction_value_x_quality"),
    (pl.col("BEME") * pl.col("ROE")).alias("interaction_value_x_roe"),
    (pl.col("r12_2") * pl.col("IdioVol")).alias("interaction_momentum_x_ivol"),
    (pl.col("LME") * pl.col("BEME")).alias("interaction_size_x_value"),
)

INTERACTIONS = [c for c in features.columns if c.startswith("interaction_")]
CONSTRUCTED = COMPOSITES + INTERACTIONS
FEATURE_COLS = RELEASED + CONSTRUCTED
print(f"Interactions: {len(INTERACTIONS)}")
# 显示文字：特征矩阵：`{len(FEATURE_COLS)}` 列（原始发布 `{len(RELEASED)}`，自行构造 `{len(CONSTRUCTED)}`）
print(
    f"Feature matrix: {len(FEATURE_COLS)} columns ({len(RELEASED)} released, "
    f"{len(CONSTRUCTED)} constructed)"
)

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时间约束

# %% [markdown]
# <a id="d1-every-operation-and-the-window-it-sees"></a>
#
# ### D.1 各项操作读取哪些窗口
#
# | 操作 | 位置 | 读取的行 | 窗口 |
# |---|---|---|---|
# | 筛选窗口 | B | 本行 | 无 |
# | 原样传递发布特征 | C.1 | 本行 | 无 |
# | 族内均值 | C.2 | 本行的成员列 | 无 |
# | 两项排名相乘 | C.3 | 本行 | 无 |
#
# 所有矩阵值仅取决于自身所在行，没有用滚动、扩展窗口、排名或横截面聚合来构造特征。E、F 节会按时间戳分组统计覆盖率，并为图形计算月内百分位数，但这些结果不写入产物。供应方的窗口属于上游，记录在清单中；下图绘出它们，方便矩阵使用者了解各列对应的范围。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="months",
    title="Accounting families become knowable six months after their period",
    subtitle=("Register lookback and lag, in months; zero is the decision date"),
    alt=(
        "Horizontal bars, one per register family, spanning the months each family's window "
        "reads and ending at a gap equal to the months before it becomes knowable. Thirteen "
        "bars. Seven stop six months short of the decision timestamp, their gap drawn hatched: "
        "value, quality, investment, other, composite accounting, composite investment and "
        "interaction accounting. Six reach the decision: momentum, risk, composite momentum, "
        "interaction momentum, and the two mixed groups, which pair an accounting member with "
        "a price member and so span 18 months with no gap. Momentum spans the longest window "
        "at 36 months; the investment rows span 24."
    ),
)

# %% [markdown]
# <a id="d2-warmup-asserted"></a>
#
# ### D.2 通过断言核对预热期
#
# `warmup_audit` 根据各构造列的窗口跨度，以价格柱数规定最早可出现非空值的位置。若提前出现值或整列均为空，则报错。
#
# **审计的范围与边界。** 原始发布列已经是完整样本，上游删除了预热期空值；若按清单回看长度检查，这些列会全部失败，测到的只是供应方的筛选方式，所以不纳入审计。自行构造的列只依赖本行，没有自己的时间窗口，下限为零。因此实际会触发的分支是整列为空，例如成员清单拼错时。
#
# 这里实际可能出错的是成员清单，两条断言对此作检查。首先，清单的模式必须将原始列完整划分，每列恰好归属一次，且不允许空族；模式拼写出错会破坏此条件。其次，经独立方法重新计算，每项综合指标必须等于所声明成员的均值，可检出 `family_mean` 的错误。面板完整并不自动让这两条断言通过。

# %%
census = warmup_audit(features, dict.fromkeys(CONSTRUCTED, 0), entity=ENTITY)
print(census)

# 核对全部七项综合指标，而不限于直接从原始列构造的四项：三项跨族指标各自平均两个综合指标，因此其声明成员就是那两项。
COMPOSED_OF = {
    "composite_value": MEMBERS["value"],
    "composite_quality": MEMBERS["quality"],
    "composite_investment": MEMBERS["investment"],
    "composite_momentum": MOMENTUM_12M,
    "composite_value_quality": ["composite_value", "composite_quality"],
    "composite_value_momentum": ["composite_value", "composite_momentum"],
    "composite_quality_momentum": ["composite_quality", "composite_momentum"],
}
assert set(COMPOSED_OF) == set(COMPOSITES), (
    f"composites built but not audited: {sorted(set(COMPOSITES) - set(COMPOSED_OF))}"
)

# 1. 清单完整划分原始列：各列恰好归属一次，各族均非空
claimed = [c for family in FAMILIES for c in RELEASED if family.matches(c)]
assert sorted(claimed) == sorted(RELEASED), (
    "the register does not claim the released columns exactly once: "
    f"{sorted(set(claimed) ^ set(RELEASED))} claimed twice or not at all"
)
resolved = {f.name: [c for c in FEATURE_COLS if f.matches(c)] for f in FAMILIES}
empty = sorted(name for name, cols in resolved.items() if not cols)
assert not empty, f"register families that claim no column in the matrix: {empty}"

# 2. 每项综合指标等于其声明成员独立重算的均值
for name, members in COMPOSED_OF.items():
    independent = features.select(members).mean_horizontal()
    gap = (features[name] - independent).abs().max()
    assert gap is not None and gap < 1e-12, (
        f"{name} does not equal the mean of {members}: max gap {gap}"
    )
# 显示文字：清单对全部 `{len(RELEASED)}` 个原始发布列各认领一次
print(f"Register claims all {len(RELEASED)} released columns exactly once")
# 显示文字：全部 `{len(COMPOSED_OF)}` 项综合指标均等于声明成员的均值
print(f"All {len(COMPOSED_OF)} composites equal the mean of their declared members")

# %% [markdown]
# <a id="d3-rebuild-without-the-holdout-and-compare"></a>
#
# ### D.3 排除留出期后重建并比较
#
# 要验证没有前视，最有力的证据是排除留出期不会改变任何数值。仅用留出期前的行重建面板，再将完整构建截取至相同行逐值比较。向后看的统计只看各行之前的历史，行内统计只看本行，二者都不应改变；若某参数曾在整列上拟合，就可能出现变化，即使没人事先标记它也能检出。


# %%
def build(panel: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在 *panel* 上重跑 C.1 至 C.3，确保重建与初次构建走同一路径。
    """Run C.1 to C.3 over *panel*, so the rebuild is the same code path as the build."""
    out = panel.select(PANEL_KEY + RELEASED)
    out = family_mean(out, MEMBERS["value"], "composite_value")
    out = family_mean(out, MEMBERS["quality"], "composite_quality")
    out = family_mean(out, MEMBERS["investment"], "composite_investment")
    out = family_mean(out, MOMENTUM_12M, "composite_momentum")
    out = out.with_columns(
        ((pl.col("composite_value") + pl.col("composite_quality")) / 2).alias(
            "composite_value_quality"
        ),
        ((pl.col("composite_value") + pl.col("composite_momentum")) / 2).alias(
            "composite_value_momentum"
        ),
        ((pl.col("composite_quality") + pl.col("composite_momentum")) / 2).alias(
            "composite_quality_momentum"
        ),
    )
    return out.with_columns(
        (pl.col("BEME") * pl.col("PROF")).alias("interaction_value_x_quality"),
        (pl.col("BEME") * pl.col("ROE")).alias("interaction_value_x_roe"),
        (pl.col("r12_2") * pl.col("IdioVol")).alias("interaction_momentum_x_ivol"),
        (pl.col("LME") * pl.col("BEME")).alias("interaction_size_x_value"),
    )


# %%
agreement = assert_values_agree(
    features.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START)),
    build(firm_chars.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START))),
    columns=FEATURE_COLS,
    keys=PANEL_KEY,
)
# 显示文字：比较了 `{agreement['rows compared'].max():,}` 行留出期前数据的 `{len(FEATURE_COLS)}` 列。
print(
    f"Compared {len(FEATURE_COLS)} columns over "
    f"{agreement['rows compared'].max():,} pre-holdout rows."
)
# 显示文字：各列中的最大差异：`{agreement['max abs difference'].max():g}`
print(f"Largest disagreement in any of them: {agreement['max abs difference'].max():g}")
# 显示文字：一侧有值另一侧为空的个数：`{agreement['null only on one side'].sum()}`
print(
    f"Values present on one side and null on the other: {agreement['null only on one side'].sum()}"
)

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 组装矩阵与检查覆盖率
#
# 面板键为 `symbol` + `timestamp`，并断言其唯一。原始面板的两列被排除，理由如下：
#
# | 排除列 | 原因 |
# |---|---|
# | `ret` | 已实现收益是结果变量，由 `02_labels` 负责 |
# | `split` | 作者原有的训练/测试划分，已由本研究的 `evaluation` 区块取代 |
#
# **只采用一项缺失值策略，并只执行一次。** 发布数据只含完整样本，因此直接断言完整：在窗口内，每项发布特征都必须完整；成员有值时，相应构造列也必须有值。不丢弃任何行，所以产物与原发布的行集合一致。如果这个条件不再成立，下面的断言会立即报错。

# %%
assert features.select(PANEL_KEY).n_unique() == len(features), "panel key is not unique"

null_counts = {c: features[c].null_count() for c in FEATURE_COLS}
populated = {c: n for c, n in null_counts.items() if n}
assert not populated, f"released panel is not complete: {populated}"

labels = (
    pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")
    .select(PANEL_KEY)
    .filter(pl.col("timestamp").is_between(pl.lit(WINDOW_START), pl.lit(WINDOW_END)))
)
joined = features.select(PANEL_KEY).join(labels, on=PANEL_KEY, how="inner")
assert joined.height == len(features) == labels.height, (
    f"feature and label identities do not align one to one: {len(features):,} features, "
    f"{labels.height:,} labels, {joined.height:,} joined - the two panels are keyed on "
    "different firm identities"
)

coverage = (
    features.group_by("timestamp")
    .agg(
        [
            pl.mean_horizontal(pl.col(c).is_not_null() for c in members).mean().alias(family)
            for family, members in MEMBERS.items()
            if members
        ]
        + [
            pl.mean_horizontal(pl.col(c).is_not_null() for c in COMPOSITES)
            .mean()
            .alias("composite"),
            pl.mean_horizontal(pl.col(c).is_not_null() for c in INTERACTIONS)
            .mean()
            .alias("interaction"),
        ]
    )
    .sort("timestamp")
)

plot_coverage_through_time(
    coverage,
    title="Every family is complete in every month the release publishes",
    subtitle=("Non-null share per family per month; watch for any dip below one"),
    alt=(
        "Non-null share per feature family plotted monthly. All eight families sit flat at "
        "1.0 across the whole window, with no dips."
    ),
)

# %% [markdown] tags=["results"]
# <a id="e-what-the-matrix-contains"></a>
#
# ### E. 矩阵中有什么
#
# 下面单元格展示即将写入的矩阵，包括行数、键、逐月横截面规模，以及各登记族的列数。

# %%
per_month = features.group_by("timestamp").len()["len"]
# 显示文字：行数：`{len(features):,}`  键：`{' + '.join(PANEL_KEY)}`
print(f"Rows: {len(features):,}   key: {' + '.join(PANEL_KEY)}")
# 显示文字：公司数：`{features['symbol'].n_unique():,}`  月份数：`{features['timestamp'].n_unique()}`
print(f"Firms: {features['symbol'].n_unique():,}   months: {features['timestamp'].n_unique()}")
# 显示文字：每月横截面规模：最小 `{per_month.min():,}`，中位 `{int(per_month.median()):,}`，最大 `{per_month.max():,}`
print(
    f"Cross-section per month: min {per_month.min():,}  median {int(per_month.median()):,}  "
    f"max {per_month.max():,}"
)
# 显示文字：特征数：`{len(FEATURE_COLS)}`
print(f"Features: {len(FEATURE_COLS)}")
released_min = min(features[c].min() for c in RELEASED)
released_max = max(features[c].max() for c in RELEASED)
# 显示文字：原始发布特征的取值范围为 [`{released_min:.3f}`，`{released_max:.3f}`]
print(f"Released characteristics span [{released_min:.3f}, {released_max:.3f}]")

register_frame(FAMILIES, columns=FEATURE_COLS).select(
    ["family", "columns", "role", "representation"]
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的形态
#
# 从四个描述性角度观察：分布形状、随时间的离散情况、冗余和持续性。这里不计算 IC；`04_evaluation` 衡量预测力，并结合跨折稳定性和假发现控制。本节要核实各列形状是否符合清单描述，以及它们是否独特、稳定到值得进入筛查。
#
# **以下图表只读取开发期数据。** E 节生成完整面板，因为下游需要为留出期评分。这里读者会判断哪些特征值得保留，有没有附加量化指标，这种判断都属于选择，故仅使用边界之前的行。
#
# 下方的聚类结果**仅供本笔记本描述使用**。`04_evaluation` 将自行建立两两 Spearman 矩阵，对每项特征作判断。本图是在评分前帮助读者了解矩阵携带多少种不同排序。对开发面板使用固定种子抽取 200,000 行，足以将相关估到两位小数，也使计算全矩阵的两两秩相关成本可控。
#
# 读树状图时看分支的连接位置。若连接两列的分支位于虚线切割点右侧，则两列同簇。图后的单元格逐项综合指标列出相关的成员关系。

# %%
development = features.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START))
# 显示文字：F 节读取 `{len(features):,}` 行中的 `{len(development):,}` 行（末日为 `{development['timestamp'].max()}`，留出期开始于 `{HOLDOUT_START}`）
print(
    f"Section F reads {len(development):,} of {len(features):,} rows "
    f"({development['timestamp'].max()} is the last, holdout starts {HOLDOUT_START})"
)

# %%
plot_feature_distributions(
    development,
    MEMBERS["value"],
    title="The released ranks are uniform on the provider's interval, not bell-shaped",
    subtitle="Value family, pooled across development months; tails clipped at 0.5%",
    alt=(
        "Six histograms, one per value characteristic. Each is flat across the interval "
        "minus 0.5 to 0.5 rather than peaked in the middle, which is what a cross-sectional "
        "rank transform produces."
    ),
)

# %%
plot_cross_sectional_dispersion(
    development,
    "composite_value",
    title="Spread in the value composite is stable across three decades",
    subtitle="10th-90th percentile band with the median, taken within each month",
    alt=(
        "A band between the 10th and 90th percentile of the value composite computed within "
        "each month, with the median through it. The band holds a near-constant width across "
        "the window."
    ),
)

# %%
clusters = plot_redundancy_clusters(
    development,
    FEATURE_COLS,
    cut=REDUNDANCY_CUT,
    title="Only the momentum composite clusters with all the columns it averages",
    subtitle=(
        r"Distance is $1-|\rho_s|$ over Spearman ranks, so the dashed cut at "
        rf"{1 - REDUNDANCY_CUT:.1f} is $|\rho_s|={REDUNDANCY_CUT}$"
    ),
    alt=(
        "A dendrogram over every column of the matrix, drawn from a distance of 1.0 on the left "
        "down to 0.0 on the right, with each column named along the right edge. A dashed "
        "vertical line marks the cut. Two columns belong to the same cluster when the branch "
        "joining them meets to the right of that line; most branches meet well to the left of "
        "it, so most columns stand alone. One of the two largest groups to the right of the cut "
        "holds the momentum composite together with the two return characteristics it averages "
        "and the two cross-family composites built from it. The cell below counts the clusters and "
        "lists, for each composite, which of its own members ended up beside it."
    ),
)

# %%
decision_dates = development["timestamp"].unique().sort().to_list()
plot_persistence(
    development,
    ["composite_value", "composite_quality", "r12_2"],
    entity=ENTITY,
    max_lag=PERIODS_PER_YEAR,
    decision_dates=decision_dates,
    title="Accounting composites persist at 12 months; momentum has reversed",
    subtitle=("Left: per-firm autocorrelation by lag. Right: month-to-month rank correlation"),
    alt=(
        "Two panels. On the left, autocorrelation against lag in months for two accounting "
        "composites and 12-month momentum; the accounting series decay slowly and momentum "
        "decays faster. On the right, month-to-month rank correlation for the same three."
    ),
)

# %% [markdown] tags=["results"]
# <a id="f-redundancy-as-numbers"></a>
#
# ### F. 用数字查看冗余
#
# 树状图展示了聚类结构。这里补充两项计数：把排序高度相关的特征归在一起后，矩阵共分成多少簇；对每个综合指标而言，参与求均值的列中有多少与该指标同簇。两项计数都只使用开发期的数据行。
#
# 这里采用平均连接法。每次合并两个簇时，先将一个簇中的每一列与另一个簇中的每一列配对，再取所有跨簇列对距离的*平均值*作为两簇之间的距离。因此，即使两列之间的 Spearman 秩相关系数绝对值低于 0.7，它们仍可能同簇。下文报告的是在指定距离处切分树状图所得的簇数；0.7 并非同簇内每一对列都必须达到的相关强度。

# %%
n_clusters = len(set(clusters.values()))
largest = max(sum(1 for v in clusters.values() if v == c) for c in set(clusters.values()))
shared = sum(1 for c in set(clusters.values()) if sum(1 for v in clusters.values() if v == c) > 1)
# 显示文字：在距离 `{1 - REDUNDANCY_CUT:.1f}` 处切分，`{len(FEATURE_COLS)}` 列得到 `{n_clusters}` 个平均连接簇
print(
    f"Average-linkage clusters cut at distance {1 - REDUNDANCY_CUT:.1f}: "
    f"{n_clusters} over {len(FEATURE_COLS)} columns"
)
# 显示文字：包含多列的簇：`{shared}` 个；最大簇含 `{largest}` 列
print(f"Clusters holding more than one column: {shared}; the largest holds {largest}")

for name, members in COMPOSED_OF.items():
    together = sorted(m for m in members if clusters[m] == clusters[name])
    # 显示文字：`{name}`：`{len(members)}` 个组成成员中 `{len(together)}` 个与它同簇 — `{together}`
    print(f"  {name}: {len(together)} of {len(members)} members in its cluster - {together}")

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 写出产物
#
# 使用 `write_artifact` 写入矩阵，同时在 Parquet 文件旁生成摘要文件。该文件记录面板键、本笔记本为写入者，以及对实际使用的输入列与窗口计算的摘要。这样下游能核实所读矩阵是否确由预期的数据版本生成。
#
# | 产物 | 使用者 |
# |---|---|
# | `features/financial.parquet` | [`04_evaluation`](04_evaluation.ipynb) 逐列筛查并写出每项特征的决定，以及后续建模阶段 |
# | `features/financial.parquet.digest.json` | 手工核查下游结果来自哪次矩阵构建的读者或维护者 |

# %%
matrix = features.select(PANEL_KEY + FEATURE_COLS).sort(PANEL_KEY)

record = write_artifact(
    matrix,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/us_firm_characteristics/03_financial_features.py",
    inputs={
        "load_firm_characteristics": value_digest(
            firm_chars.select(PANEL_KEY + RELEASED).sort(PANEL_KEY)
        ),
    },
)

print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}")
# 显示文字：行数 `{record['n_rows']:,}`  摘要 `{record['digest']}`
print(f"  rows {record['n_rows']:,}   digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，又应当覆盖什么
#
# 刚写出的文件要回答两个问题。先看各列：有多少缺失、恰为零的比例、极端值偏离主体多远、是否存在常量。越过阈值需要解释，不能凭此单独定性。某特征只在部分公司有值，可能因为披露是自愿的；没有任何公司有值则是缺陷。
#
# 第二个问题无法由空值计数回答。**覆盖率应相对于标签声明的键衡量。** 某个 `(symbol, timestamp)` 若有标签却缺少特征行，就不会被任何模型评分；在拟合前，所有模型族已一同失去该观测。
#
# 此处像阶段 02 一样采用严格要求。**矩阵是附带发布特征的公司–月份面板**，不在价格序列上另做向后窗口，因此没有预热期，也不会在样本末端越界。不论某公司–月份有无特征发布，该行都应存在。标签所声明的每个键都应有一行，任何缺失都是本阶段造成的。

# %%
report = quality_report(
    matrix,
    name="financial features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity="symbol",
    session="timestamp",
)
render_quality_report(report)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **矩阵精确覆盖标签总体：804,530 个公司–月份共覆盖 804,530 个，没有缺失或额外记录。** 在可作的三种声明中，这是最严格的一种，也是此处唯一合理的一种，因为没有特征需要预热。矩阵直接附带已发布的公司特征，不从价格序列构造滚动窗口，所以既无窗口需要填满，也无远期收益会延伸到样本末端以外。不论有无当月特征发布，公司–月份行都存在。
#
# 此处缺少任何一个键，都将意味着本阶段丢行；实际一个也没有。真正可能变化的是*行内*的特征覆盖：某特征可能只在自愿披露的公司中出现，下面的空值比例可显示哪些列如此。模型阶段必须处理的是这些列内情况，与面板行集合是否完整属于不同问题。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 如果面板在发布时已经过横截面排名，时点问题便移到了上游。本阶段构造特征时不拟合参数，每个值也只依赖本行。因此，可以仅用留出期之前的行重建面板，再与完整面板中相同行的值逐一比较，以此验证时间约束。
# 2. 应说明审计能够检查什么。供应方只发布完整观测，预热期的空值已经删除，这里设置的任何断言都无法据此还原清单所记的窗口。明确说明这个限制，比设置一个因已无对象可查而必然通过的断言更有意义。
# 3. 综合指标必须确实对其声明的成员取均值。为验证这一点，D.2 节用独立的方法根据声明的成员重算每个综合指标，并通过断言核实清单中的匹配模式将每个发布列恰好归入一个特征族。应选择能在现有数据上检出错误的检查：面板中处处非空时，无论综合指标实际包含哪些成员，单查空值都会通过。
# 4. 如果发布方已保证只提供完整观测，空值策略就是用断言核验这项保证，无需再叠加规则。根据数据框中碰巧排在最前面的列丢弃行，会引入一条无人选定的筛选规则，而且直到数据发生变化，这条规则都不会显现。
# 5. 公司标识是产物必须遵守的约定。把数组展平成面板时，有两种位置看起来都像标识符：公司在固定轴上的位置可以标识公司，行在筛选后的横截面中的位置则不能。因此，E 节通过断言核实特征面板与标签能按键一对一连接。
#
# **已知局限。** 清单记录的回看期依据供应方说明的惯例和部分特征名称标明的窗口。发布方未披露每项特征实际使用的估计窗口。`other` 族收纳其余特征，没有单一的研究假设，因此对该族作整体解读的意义小于对五个具名族作同样解读的意义。
#
# **下一步**：[`04_evaluation`](04_evaluation.ipynb) 将结合 HAC 不确定性估计、符号在各折间的稳定性和假发现控制，筛查这些特征。
