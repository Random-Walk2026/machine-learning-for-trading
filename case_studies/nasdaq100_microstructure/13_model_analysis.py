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
# <a id="model-analysis-nasdaq-100-microstructure"></a>
#
# # 模型分析：NASDAQ-100 市场微观结构
#
# 本笔记本评估 NASDAQ-100 市场微观结构案例中训练的所有预测模型，回答一个问题：**模型学到的信号中，哪些真实存在、表现稳定，值得纳入回测？**
#
# 这是全书频率最高的案例。声明的股票池包含 115 只 NASDAQ-100 成分股，其中 113 只有价格和预测数据。策略每 15 分钟决策一次，预测目标（`fwd_ret_15m`）是未来 15 分钟的收益率。这里的根本问题与日频案例不同：在日内预测期限上，订单流失衡、买卖价差变化、成交量模式等微观结构信息究竟有无预测价值，还是仅仅反映了噪声？
#
# 有两个原因使这里的证据没有数据行数所暗示的那么充分。2020-2021 年间只有两个前向滚动验证折，因此每项关于稳定性的判断都只基于两个独立窗口。此外，下文报告的秩相关系数很小，这是测量结果，并非这一预测期限的固有属性。Spearman 相关系数与尺度无关，因此，即使十五分钟收益率只有一个基点的几分之一，也不会限制相关系数的大小：如果预测排序与这些收益率的实际排序完全一致，得分就是 1.0。单根 K 线的收益率很小，真正受到限制的是给定相关系数的交易价值，因为它在每笔交易中捕捉到的优势，与交易必须跨越的买卖价差处于同一数量级。这涉及交易成本和再平衡频率，留待回测和成本分析笔记本解答。
#
# **学习目标**：
# - 按照能使各模型族代表相互比较的条件，为每个模型族选择一个代表性预测集
# - 结合区间解读秩相关系数，判断何时证据不足以区分两个模型族
# - 检查模型的预测区间在后续时期能否达到标称覆盖率，这与模型能否准确排序是两个不同的问题
# - 在预测得分排名中排除处理效应估计值
#
# **前置条件**：须先运行本案例第 11–15 章的模型训练笔记本。线性模型和 GBM 的结果来自注册表，深度学习模型的结果来自训练流程。
#
# **对应章节**：本笔记本衔接第 III 部分（模型，第 11–15 章）与第 IV 部分（策略实施，第 16–20 章）。第 11–15 章的章节分析笔记本对每个模型族进行*跨案例*比较，这里则在*同一数据集内*比较所有模型族。

# %%
# 中文说明
# 在同一个已注册的完整集合上比较所有已声明的模型族。
"""Compare every declared model family on one registered, complete population."""

import numpy as np
import polars as pl
import yaml

from case_studies.research import (
    CausalResult,
    Result,
    read_only_study,
    superseded_members,
)
from case_studies.utils.model_analysis import (
    align_join_clock,
    best_model_per_family_fast,
    fold_performance_matrix,
    load_all_metrics,
    load_fold_metrics_from_registry,
    load_gbm_feature_importance,
    prediction_bucket_monotonicity,
    prediction_correlation_matrix,
    regime_conditional_ic,
)
from case_studies.utils.model_viz import (
    plot_bucket_monotonicity,
    plot_correlation_matrix,
    plot_cv_timeline,
    plot_feature_importance_heatmap,
    plot_fold_boxplot,
    plot_fold_heatmap,
    plot_label_horizon_forest,
    plot_learning_curves,
    plot_regime_bars,
)
from case_studies.utils.notebook_contracts import (
    declared_population_members,
    degenerate_prediction_hashes,
    excluded_families,
    filter_active_model_rows,
)
from case_studies.utils.notebook_render import conformal_coverage_diagnostic

# %% tags=["parameters"]
CASE_STUDY = "nasdaq100_microstructure"
PRIMARY_LABEL = "fwd_ret_15m"
REGRESSION_LABELS = ["fwd_ret_15m", "fwd_ret_5m", "fwd_ret_60m"]
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
REGIME_WINDOW = 252
# 各执行笔记本发布的预测集集合。这里按名称引用，而非按哈希值引用：名称指向当前生效的版本，因此重新拟合的结果取代前一版本后，无须修改本笔记本即可读到新版本，同时仍可按哈希值读取每个已被取代的快照。
#
# 四种序列模型架构分别发布一个集合，共四个，因为每种架构都有自己的笔记本，而每次运行都会在拟合前声明自己的集合。因此，集合键不一定代表整个模型族：`linear` 和 `gbm` 各指一个完整的模型族，四个序列模型名称则各指 `deep_learning` 的一个子集。`POPULATION_SLICES` 记录了这一区别，因为下文检查成员时，要将每个已声明的集合与归属于它的记录核对，而非与该模型族注册的全部记录核对。
LINEAR_POPULATION = "nasdaq100_microstructure-linear-validation-v1"
GBM_POPULATION = "nasdaq100_microstructure-gbm-validation-v1"
NLINEAR_POPULATION = "nasdaq100_microstructure-nlinear-validation-v1"
LSTM_POPULATION = "nasdaq100_microstructure-lstm_h64-validation-v1"
TCN_POPULATION = "nasdaq100_microstructure-tcn-validation-v1"
PATCHTST_POPULATION = "nasdaq100_microstructure-patchtst-validation-v1"
# 本笔记本读取数据的位置。留空表示使用正式注册表。冒烟测试运行时传入其写入数据的工作区以及上面对应的集合名称，因为缩小规模的运行以自己的名称发布集合，在该工作区中无法解析正式名称。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 本笔记本只读取数据，不注册任何内容。这决定了它打开注册表的方式，两种方式的差别会直接影响结果。通过 `open_study` 的每条路径最终都会调用 `Study.activate()`，它会改写 `ML4T_OUTPUT_DIR`，使新值在进程的剩余时间内生效，并清除以它为键的缓存。因此，后续每次调用 `get_case_study_dir` 得到的目录都与此处解析出的目录不同。在正式执行层级下，如果未指定工作区，就会走 `Study.regenerate` 这条路径。除非 `features`、`labels` 和 `run_log` 都是符号链接，否则它会直接拒绝执行。维护者的工作树满足这一条件，全新克隆的仓库都不满足。在预览层级下，这条路径会把笔记本指向 `.preview/<case>`，而 `activate()` 会在那里创建一个*空*注册表。这里实际测得，目录中的已注册预测集从 30 个变成了 0 个，下文的比较虽然报告成功，实际上什么也没比较。
#
# `read_only_study` 不会触发激活：它根据给定的执行层级和工作区解析根目录，并返回指向该目录的 `Study.at`。`CASE_DIR` 就是这个根目录，本笔记本对目录清单、版本沿革、集合和产物的所有查询都从这里读取结果。

# %%
study = read_only_study(
    CASE_STUDY,
    workspace=WORKSPACE or None,
    execution_tier=EXECUTION_TIER,
    entry_point="13_model_analysis",
)
CASE_DIR = study.root

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
n_assets = setup["universe"]["n_assets"]

# 成本结构：nasdaq100 使用 friction_floor_bps + spread_assumptions
cost_range = setup["costs"].get(
    "per_leg_cost_bps_range",
    [
        setup["costs"].get("spread_assumptions", {}).get("large_cap_bps", [1, 3])[0],
        setup["costs"].get("friction_floor_bps", 5),
    ],
)

# 显示文字：案例研究：`{CASE_STUDY}`
print(f"Case Study: {CASE_STUDY}")
# 面板数据的频率为一分钟（`config/backtest/base.yaml::calendar.data_frequency`），决策网格的间隔为十五分钟（`decision.cadence_by_label`）。把 K 线称为十五分钟 K 线会混淆这两种频率，而两者的差异正是本案例要研究的问题：模型在每个能给出预测的分钟都接受评分，策略则每十五根 K 线才行动一次。
# 显示文字：股票池：`{n_assets}` 只 NASDAQ-100 股票，每 15 分钟决策一次
print(f"  Universe: {n_assets} NASDAQ-100 stocks, decisions every 15 minutes")
# 显示文字：标签：`{PRIMARY_LABEL}`（未来 15 分钟收益率）
print(f"  Label: {PRIMARY_LABEL} (next 15-min return)")
# 显示文字：交叉验证：`{n_splits}` 个前向滚动验证折，训练期=`{train_size}`，验证期=`{val_size}`
print(f"  CV: {n_splits} walk-forward folds, train={train_size}, val={val_size}")
# 显示文字：留出集：自 `{holdout_start}` 起
print(f"  Holdout: {holdout_start} onwards")
# 显示文字：交易成本：单边 `{cost_range[0]}`–`{cost_range[1]}` 个基点
print(f"  Trading costs: {cost_range[0]}–{cost_range[1]} bps per leg")
if excluded_families(CASE_STUDY):
    # 显示文字：有效模型筛选：暂时排除 `{', '.join(sorted(excluded_families(CASE_STUDY)))}`，等待修正后重新运行
    print(
        "  Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-what-is-the-prediction-problem"></a>
#
# ## 1. 要预测什么？
#
# **主要目标元组**：`fwd_ret_15m` | 回归 | IC | 每 15 分钟再平衡
#
# 我们预测每只 NASDAQ-100 成分股未来 15 分钟的收益率，并在每个决策时点对这些股票进行相对排序。模型需要给出同一时点的横截面排名，并在整个交易日内反复完成这一任务。
#
# 全部特征都来自市场微观结构：相对买卖价差、盘口深度失衡、报价到达率、微观价格偏离、有符号成交量占比、逐笔价格变动失衡、成交价与买卖中间价之差、多个期限（5m、15m、30m）的已实现波动率、Kyle 的 lambda（价格冲击）、FINRA 场外成交占比，以及时段指标。每个原始特征还对应一个横截面 z 分数版本，名称以 `xs` 为后缀，用于衡量该股票此刻的微观结构状态相对股票池中其他股票有多极端。
#
# 这与基于日频动量的案例有根本区别。这里即便存在信号，也来自订单流压力、流动性失衡和短暂的定价偏差，而非持续数周的价格趋势或持有收益。股票池较为同质（均为美国大盘科技股），因此横截面离散度低于涵盖多种资产或多种市值规模的投资标的池。
#
# 2020–2021 年间只有 2 个前向滚动验证折（每折训练 6 个月，验证 6 个月），统计证据因此十分有限。对任何发现都必须极为谨慎地解读。

# %% [markdown]
# 下文每行对应一个已注册的预测集，能否纳入比较取决于一个条件：`complete`。这里统一应用该条件，无须等到绘制每幅图时再筛选，从而保证所有图表都只使用符合比较条件的记录。
#
# `complete` 不仅仅表示“运行已结束”。运行中途失败仍会在注册表中留下记录，其得分只是已完成各折的平均值，与其他记录报告的统计量口径不同。目录要求多个条件同时成立才将 `complete` 判为真，采用当前标识方案就是条件之一：在引入标识方案前注册的记录不含拟合所用标签和特征的摘要值，因此无法核实训练时使用了哪些数据。这些记录仍可查看，但不能纳入比较。
#
# 这里有意不检查执行层级。预览是在临时工作区中进行的缩小规模的计算，因此本笔记本能否看到预览记录，取决于 `study` 打开了哪个注册表，而非某一列的值。如果再按执行层级筛选，预览运行自身的记录也会被无条件排除，因此通过注册表读取时同样不检查执行层级。
#
# 正是这项修正使本笔记本得以恢复运行。此前的选择范围是注册表中的所有记录，筛选时只剔除案例明确排除的模型族。因此，选作模型族代表的可能是一条使用旧标识或结果不完整的记录，而表中对此没有任何提示。

# %%
# 先根据目录判定记录能否纳入比较，再按 prediction_hash 连接，将判定结果应用于指标数据框。能否比较以目录为准；指标加载器则提供下文绘图所需的更详细的逐行数据，包括 ic_mean_daily、HAC 区间和 t 统计量，这些都不在目录列出的指标中。分别从两处读取，就能同时保留筛选依据和详细指标。如果完全改用目录，可用列就会减少，森林图每个单元格中的区间也会悄然消失。
# `complete` 描述的是记录本身，而是否被取代取决于发布这条记录所用的名称。重新拟合后，旧版本的记录仍然完整，其标识也仍符合当前方案，因为写入时使用的模式版本并未改变。因此，如果只根据目录筛选，就会把同一名称的两个版本放在同一张比较表中，下文选出的模型族代表可能来自其中任何一个版本。表面上看不出问题，但这张表实际上同时回答了两个问题。
#
# 这两个调用都接受研究对象作为参数。对于 `Study.at` 句柄，这相当于直接指定目录：`root` 和 `release_case_root` 都是 `CASE_DIR`，而 `PredictionCatalog.table` 遇到只读研究对象时会直接读取这一个注册表。`14_backtest` 中对应的调用是 `prediction_rows_at` 和 `superseded_members_at`，它们直接接受目录参数，因为该笔记本要注册回测，因而根本不持有研究对象。
_catalog = study.predictions.table()
_retired = superseded_members(study)
_admissible = pl.col("complete") & ~pl.col("prediction_hash").is_in(list(_retired))
_ok = _catalog.filter(_admissible).select("prediction_hash")
_rejected = _catalog.filter(~_admissible)

# 当注册表中没有已评分的记录时，`load_all_metrics` 返回一个没有任何列的空数据框，因此后续的每个表达式都会因缺少列而失败，掩盖了真正的原因。值得为此增加一个判断分支：“尚无任何模型拟合结果写入此注册表”能让读者知道该如何处理，而 `unable to find column "label"; valid columns: []` 做不到这一点。
_raw_metrics = load_all_metrics(CASE_STUDY, label=None)
if _raw_metrics.is_empty():
    msg = (
        f"{CASE_DIR} holds no scored prediction sets, so there is nothing to compare. Its "
        f"catalog lists {_catalog.height} registered prediction sets. Run the model notebooks "
        "against this registry first."
    )
    raise RuntimeError(msg)

all_labels_metrics = filter_active_model_rows(
    _raw_metrics.filter(pl.col("label").is_not_null()).join(_ok, on="prediction_hash", how="inner"),
    CASE_STUDY,
)
all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

# 说明排除了哪些记录以及排除的原因，不让读者仅凭行数猜测。
if _rejected.height:
    # 检查了两个条件，因此分别报告两项计数。被取代的记录是完整的，写入时也是正确的。将它报为不完整，会让读者去排查一次从未失败的拟合。先判断是否已被取代，因为这一条件本身就足以排除记录：即使记录完整，已停用的版本也不会恢复生效。单独列出旧标识的原因恰好相反：在导致记录不完整的各种原因中，唯有这一项无法通过重跑相同的代码来消除，因为必须按当前标识方案重新拟合。
    _superseded = _rejected.filter(pl.col("prediction_hash").is_in(list(_retired)))
    _incomplete = _rejected.filter(~pl.col("prediction_hash").is_in(list(_retired)))
    _legacy = _incomplete.filter(pl.col("identity_status") == "legacy").height
    # 显示文字：`{_catalog.height}` 个已注册预测集中，有 `{_rejected.height}` 个不能纳入比较：`{_incomplete.height}` 个不完整（其中 `{_legacy}` 个使用旧标识），`{_superseded.height}` 个已被各自所属集合的后续版本取代
    print(
        f"{_rejected.height} of {_catalog.height} registered prediction sets are inadmissible: "
        f"{_incomplete.height} not complete ({_legacy} of those carry a legacy identity), "
        f"{_superseded.height} superseded by a later generation of their own population"
    )
else:
    # 显示文字：全部 `{_catalog.height}` 个已注册预测集均可纳入比较
    print(f"all {_catalog.height} registered prediction sets are admissible")

# 06_linear 和 07_gbm 发布的两个集合。上文已经判定记录可以纳入比较，因此这不是第四个筛选条件，而是核对这里比较的记录是否正是这两个笔记本在开始拟合前声明的记录。如果某个模型族对应的整组模型尚未运行，就无法解析出集合，此时会明确报告，而不会悄然省略该模型族。
# `declared_population_members` 说明了这里必须区分注册表的哪些状态，以及为何要用契约来作出判断，而不能只靠异常处理。简而言之，注册表尚未发布任何集合并不意味着它已损坏，而 `OfficialPopulation.one` 对这种状态和版本沿革断裂给出的提示完全相同。
# 集合键 -> (模型族, 涵盖的配置名称，若涵盖整个模型族则为 None)。
POPULATION_SLICES = {
    "linear": ("linear", None),
    "gbm": ("gbm", None),
    "nlinear": ("deep_learning", ("nlinear",)),
    "lstm_h64": ("deep_learning", ("lstm_h64",)),
    "tcn": ("deep_learning", ("tcn",)),
    "patchtst": ("deep_learning", ("patchtst",)),
}
POPULATIONS = {
    "linear": LINEAR_POPULATION,
    "gbm": GBM_POPULATION,
    "nlinear": NLINEAR_POPULATION,
    "lstm_h64": LSTM_POPULATION,
    "tcn": TCN_POPULATION,
    "patchtst": PATCHTST_POPULATION,
}


def _slice_rows(frame: pl.DataFrame, key: str) -> pl.DataFrame:
    # 中文说明
    # 归属于某个已声明集合的记录。
    """The rows belonging to one declared population."""
    family, config_names = POPULATION_SLICES[key]
    rows = frame.filter(pl.col("family") == family)
    if config_names is not None:
        rows = rows.filter(pl.col("config_name").is_in(list(config_names)))
    return rows


# `produced` 按模型族而非按集合统计，因为已注册记录属于该模型族的哪个集合，要由集合自身声明。只要模型族已有注册记录，而它声明的某个名称无法解析，就应拒绝继续，无论解析失败的是哪个名称。
_family_produced = {
    _family: _catalog.filter(pl.col("family") == _family).height
    for _family in {_family for _family, _ in POPULATION_SLICES.values()}
}
_population_members, _population_notes = declared_population_members(
    study,
    CASE_DIR,
    POPULATIONS,
    produced={
        _key: _family_produced.get(_family, 0) for _key, (_family, _) in POPULATION_SLICES.items()
    },
)
for _note in _population_notes:
    print(_note)

# 集合在开始拟合前声明，预测是否退化则要等到拟合后才能看出。只要有一个验证折的预测值恒定，`load_all_metrics` 就会剔除整个预测集，因为此时汇总 IC 仅根据其余各折计算，不能代表模型的结果。这些记录虽是已声明的成员，但本就不应进入排行榜。因此，比较时会将它们计入排除项并报告数量，避免把合理排除的记录误报为缺失成员。
_degenerate = degenerate_prediction_hashes(study.root)
_registered = set(_catalog.get_column("prediction_hash"))

for _family, _members in _population_members.items():
    # 检查范围限于集合自身对应的子集，而非整个模型族。四个序列模型集合都属于 `deep_learning` 模型族，因此如果仅按模型族筛选，每个集合每声明一条记录，就会被误报为另有三条未声明的记录。
    _have = set(_slice_rows(all_labels_metrics, _family).get_column("prediction_hash"))
    _dropped = _members & _degenerate
    _missing, _extra = _members - _degenerate - _have, _have - _members
    # 只有提示语的前后两部分都属实，才能打印这条提示。“所有已声明的成员都尚未产出”要查注册表才能确定，不能依据 `_have` 判断：该集合只包含*可纳入比较*的记录。即使整组模型已经运行，只要每个成员都不完整、使用旧标识或已被取代，到这里时集合也同样为空。如果将空集理解为“尚未运行”，恰好会在最需要下方检查时跳过它。“该模型族未参与任何比较”是提示的另一半，这才需要查看 `_have`：即使一个模型族的所有已声明成员都未注册，它仍可能提供其他记录。这些记录必然未经声明，正是下方 `_extra` 要拒绝的记录。
    if not (_members & _registered) and not _have:
        # 显示文字：`{_family}`：`{len(_members)}` 个已声明成员均尚未产出。该组模型尚未运行，因此该模型族不参与下文的任何比较
        print(
            f"{_family}: none of the {len(_members)} declared members has been produced yet - "
            "the cohort has not run, so this family is absent from every comparison below"
        )
        continue
    if _missing or _extra:
        raise RuntimeError(
            f"{_family}: admissible rows do not match the declared population - "
            f"{len(_missing)} declared members absent, {len(_extra)} admissible rows undeclared"
        )
    _note = f" ({len(_dropped)} declared members degenerate and excluded)" if _dropped else ""
    # 显示文字：`{_family}`：全部 `{len(_members) - len(_dropped)}` 个可比较的已声明成员均已就绪`{_note}`
    print(
        f"{_family}: all {len(_members) - len(_dropped)} comparable declared members present{_note}"
    )

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
# 显示文字：预先计算的指标：共 `{all_metrics.height}` 条记录，涵盖 `{len(families_present)}` 个模型族
print(f"Pre-computed metrics: {all_metrics.height} entries across {len(families_present)} families")

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    best_ic = sub["ic_mean"].max()
    best_ic_text = f"{best_ic:+.4f}" if best_ic is not None else "n/a"
    # 显示文字：`{fam:20s}`  `{configs:3d}` 个配置  `{checkpoints:3d}` 个检查点  最高 IC=`{best_ic_text}`
    print(
        f"  {fam:20s}  {configs:3d} configs  {checkpoints:3d} checkpoints  best IC={best_ic_text}"
    )

# 检查模型族覆盖是否完整
EXPECTED_FAMILIES = {
    "linear",
    "gbm",
    "tabular_dl",
    "deep_learning",
    "latent_factors",
    "causal_dml",
} - excluded_families(CASE_STUDY)
missing = EXPECTED_FAMILIES - set(families_present)
if missing:
    # 显示文字：[警告] 覆盖情况：已有 `{len(families_present)}` 个模型族，共应有 `{len(EXPECTED_FAMILIES)}` 个。缺少：`{', '.join(sorted(missing))}`
    print(
        f"\n[WARNING] COVERAGE: {len(families_present)} of {len(EXPECTED_FAMILIES)} model "
        f"families present. Missing: {', '.join(sorted(missing))}"
    )
    # 显示文字：下文只比较已有结果的模型族。
    print("  Comparisons below describe only the families that are present.")
else:
    # 显示文字：[OK] 预期的 `{len(EXPECTED_FAMILIES)}` 个模型族均已齐备。
    print(f"\n[OK] All {len(EXPECTED_FAMILIES)} expected model families present.")

# %% [markdown]
# <a id="how-much-of-the-period-each-prediction-set-was-scored-on"></a>
#
# ### 每个预测集的评分覆盖了多长时间？
#
# 下文的每项比较都用一个预测集代表其所属模型族，因此它的评分必须与比较对象覆盖相同的时期。即使运行中途失败，注册表中仍会留下记录，其得分只对实际完成的日期取平均，而非对要求覆盖的全部日期取平均。这样的得分往往偏高，因为较短的窗口更容易取得好成绩。
#
# `ic_n_days` 统计一个预测集的得分所依据的决策日数。这一限制在每个模型族的每个标签内分别实施，因为不同模型族的覆盖范围本来就可能不同：序列模型无法为每折开头的观测给出得分，因为在这些时点还凑不齐一个完整窗口，所以其覆盖日数少于能对每行评分的模型。按同一模型族内其他预测集的覆盖范围来筛选，才能让这样的模型族也有机会参与比较。
#
# 下表列出了实施这一限制前各模型族的覆盖情况。

# %%
coverage_by_family = (
    all_metrics.group_by("family")
    .agg(
        pl.len().alias("sets"),
        pl.col("ic_n_days").min().alias("min_days"),
        pl.col("ic_n_days").max().alias("max_days"),
    )
    .sort("family")
)
# 显示文字：各模型族对 `{PRIMARY_LABEL}` 的评分覆盖日数：
print(f"Scored-day coverage per family for {PRIMARY_LABEL}:")
print(coverage_by_family)

# %% [markdown]
# `best_model_per_family_fast` 会在每个模型族的每个标签内自行应用完整覆盖条件；如果无法确定某组的覆盖范围，它会抛出异常，而不会直接丢弃该组。

# %%
best_per_family = best_model_per_family_fast(all_metrics)

# 显示文字：各模型族的代表模型：
print("\nRepresentative model per family:")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"]))

# %%
# 阶段 2a：从注册表加载各折 IC（快速路径，无须读取预测文件）
fold_metrics = load_fold_metrics_from_registry(CASE_STUDY, label=PRIMARY_LABEL)
fold_metrics = filter_active_model_rows(fold_metrics, CASE_STUDY)
if fold_metrics.height > 0:
    # 显示文字：来自注册表的分折指标：`{fold_metrics.height}` 条记录
    print(f"Fold metrics from registry: {fold_metrics.height} entries")
else:
    # 显示文字：注册表中没有 fold_metrics，将根据原始预测计算
    print("No fold_metrics in registry - will compute from raw predictions")

# %% [markdown]
# <a id="load-the-representative-predictions-on-a-thinned-timestamp-grid"></a>
#
# ### 在抽稀的时间网格上加载代表模型的预测
#
# 下面的诊断直接读取逐行预测数据，而非已存储的汇总结果。在分钟级面板中，每个模型族就有数百万行预测。这些诊断都基于横截面：每项诊断先用某个决策时点所有有报价的证券计算该时点的横截面得分，再考察这些得分随时间如何变化。因此，每 `SAMPLE_EVERY_N` 个决策时点保留一个，可以减少需要载入内存的数据量，同时保留各统计量的测量对象，即按时间顺序排列的完整横截面。
#
# 抽稀会影响估计精度。下文的所有图表和统计量都基于抽稀后的网格，因此标准误比使用全部决策时点的完整面板时更大。上文已注册的得分按完整网格计算，不受影响。

# %%
SAMPLE_EVERY_N = 4  # 每 4 个决策时点保留一个
# 已注册产物中的列名，以及分析辅助函数读取的对应列名。
_RAW_TO_ANALYSIS = {"fold": "fold_id", "prediction": "y_score", "actual": "y_true"}
representative_preds = []

# 代表模型的记录来自目录，因此每条记录都已包含对应预测集的标识。此前这里通过手写连接查询 registry.db，重新推导该标识。这既绕过了接口，又重复查询了记录已经提供的信息，而且查询本身没有设置任何准入条件。`Result.open` 通过研究对象解析同一标识，因此如果无法解析某个哈希值，就会在这里报错，而不会悄无声息地返回零条记录。
for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family, config = row["family"], row["config_name"]
    prediction = Result.open(study, row["prediction_hash"])
    df = prediction.load()
    # `Result.load` 返回已注册的产物，其列名为 `fold`、`prediction` 和 `actual`。本笔记本将数据框传入的各个辅助函数（`fold_performance_matrix`、`select_best_checkpoint`、`cross_sectional_ic`）读取的都是 `fold_id`、`y_score` 和 `y_true`，即 `case_studies/utils/backtest_loaders.py` 将原始预测产物规范化后使用的列名（:278）。本笔记本此前通过加载器读取相同的记录，加载器已完成重命名。现在通过研究对象读取，能正确解析标识，但返回的是原始列名，因此在这里统一重命名，无须让每个调用点都处理两套列名。重命名须有条件地进行，因为有些模型族注册时就已使用规范列名，不能再改一次。
    df = df.rename({old: new for old, new in _RAW_TO_ANALYSIS.items() if old in df.columns})
    # 每 N 个决策时点保留一个，并保留所选时点的完整横截面。这只减少下方相关性图和分桶图读取的数据量。所有已注册得分均按完整网格计算，不受影响。
    if SAMPLE_EVERY_N > 1 and "timestamp" in df.columns:
        keep_ts = df["timestamp"].unique().sort().gather_every(SAMPLE_EVERY_N)
        df = df.filter(pl.col("timestamp").is_in(keep_ts))
    df = df.with_columns(
        pl.lit(family).alias("family"),
        pl.lit(config).alias("config_name"),
        pl.lit(PRIMARY_LABEL).alias("label"),
        pl.lit(row.get("checkpoint_value")).alias("checkpoint_value"),
    )
    representative_preds.append(df)
    # 显示文字：`{family}`/`{config}`：`{df.height:,}` 条预测（采样比例 1/`{SAMPLE_EVERY_N}`）
    print(f"  {family}/{config}: {df.height:,} predictions (sampled 1/{SAMPLE_EVERY_N})")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    # 显示文字：代表模型的预测总数：`{best_preds.height:,}`
    print(f"\nTotal representative predictions: {best_preds.height:,}")
else:
    best_preds = pl.DataFrame()
    # 显示文字：警告：未能加载任何原始预测
    print("WARNING: No raw predictions could be loaded")

# %%
# 时间轴上各验证折的日期范围
if best_preds.height > 0:
    _date_dtype = best_preds[DATE_COL].dtype
    if _date_dtype == pl.String:
        _date_expr = pl.col(DATE_COL).str.to_datetime(strict=False).cast(pl.Date)
    else:
        _date_expr = pl.col(DATE_COL).cast(pl.Date)
    fold_ranges = (
        best_preds.filter(pl.col("fold_id").is_not_null())
        .with_columns(_date_expr)
        .group_by("fold_id")
        .agg(
            pl.col(DATE_COL).min().alias("val_start"),
            pl.col(DATE_COL).max().alias("val_end"),
        )
        .sort("fold_id")
    )

# %% [markdown]
# <a id="figure-1-cross-validation-timeline"></a>
#
# ### 图 1：交叉验证时间轴

# %%
if best_preds.height > 0 and fold_ranges.height > 0:
    plot_cv_timeline(fold_ranges, n_splits, holdout_start)

# %% [markdown]
# 这里有两个前向滚动验证折，由 `config/setup.yaml` 中的 `evaluation.n_splits` 指定，每折均设置 `val_size: 6M`。它们提供的证据在一个维度上有限，在另一个维度上却很充足。本单元就是为了避免将一个维度的数量误读为另一个维度的数量。
#
# **参与评分的数据行很多。** 预测集按分钟级面板评分，每折约有一百个交易日，每天有几百个分钟时点参与评分，横跨 113 只股票，总计数百万行。上面的评分覆盖日数表按模型族列出了各自覆盖了多少天。决定两个模型族是否可比的是覆盖日数，而非行数：一个模型族即使覆盖的天数较少，也可能因为横截面更宽而得到更多行。
#
# **决策次数远少于评分行数，也少于单看行数可能推想的次数。** `resolve_decision_schedule` 按 `decision.cadence_by_label` 为该标签声明的频率对面板抽样：每十五分钟一次，按实际时钟确定时点，而非按行计数。因此每天约有二十次决策，而非几百次。模型在每个能给出预测的分钟都接受评分，策略则每十五根 K 线才行动一次。
#
# **仅凭两个验证折无法充分覆盖不同的市场状态，再大的样本量也无法弥补。** 两个验证折都落在 2020-2021 年间，止于 `evaluation.holdout_start` 的起点 2021-07-01。这段时期经历了新冠疫情后的复苏、模因股的剧烈波动，以及前所未有的散户交易热潮。折内各行并非从策略未来会遇到的各种市场状态中独立抽取，因此数百万行数据只能提高这一时期内的估计精度，无法说明下一时期会怎样。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了哪些模型？
#
# 比较结果之前，先梳理哪些结果可以相互比较。并非每个模型族都在每个标签上训练过，而且建模各章产出的证据类型也不同，包括预测结果、潜在结构和因果效应估计。排名只在同类证据之间进行，下表列出了各项结果所属的类型。

# %%
# 覆盖情况：模型族 × 标签 × 证据类型
EVIDENCE_TYPE = {
    "linear": "predictive",
    "gbm": "predictive",
    "tabular_dl": "predictive",
    "deep_learning": "predictive",
    "latent_factors": "structural",
    "causal_dml": "causal",
}
FAMILY_CHAPTER = {
    "linear": "Ch11",
    "gbm": "Ch12",
    "tabular_dl": "Ch12",
    "deep_learning": "Ch13",
    "latent_factors": "Ch14",
    "causal_dml": "Ch15",
}

coverage = (
    all_labels_metrics.group_by(["family", "label"])
    .agg(
        pl.col("config_name").n_unique().alias("n_configs"),
        pl.col("ic_mean").max().alias("best_ic"),
    )
    .with_columns(
        chapter=pl.col("family").replace(FAMILY_CHAPTER),
        evidence=pl.col("family").replace(EVIDENCE_TYPE),
    )
    .sort(["family", "label"])
)

# 显示文字：覆盖情况：模型族 × 标签
print("Coverage Map: Families × Labels")
print(coverage.select(["chapter", "family", "label", "evidence", "n_configs", "best_ic"]))

# %%
# 主标签覆盖情况汇总
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
predictive_families = primary_coverage.filter(pl.col("evidence") == "predictive")[
    "family"
].to_list()
structural_families = primary_coverage.filter(pl.col("evidence") == "structural")[
    "family"
].to_list()
causal_families = primary_coverage.filter(pl.col("evidence") == "causal")["family"].to_list()
all_labels = sorted(coverage["label"].unique().to_list())

# 显示文字：主标签（`{PRIMARY_LABEL}`）：
print(f"\nPrimary label ({PRIMARY_LABEL}):")
# 显示文字：预测模型族：`{predictive_families}`
print(f"  Predictive families: {predictive_families}")
# 显示文字：结构模型族：`{structural_families or 'none'}`
print(f"  Structural families: {structural_families or 'none'}")
# 显示文字：因果模型族：`{causal_families or 'none'}`
print(f"  Causal families: {causal_families or 'none'}")
# 显示文字：训练涉及的所有标签：`{all_labels}`
print(f"\nAll labels trained: {all_labels}")

# %% [markdown]
# 本案例用主标签训练了三个预测模型族，即 `linear`、`gbm` 和 `deep_learning`，还用它们构建了集成模型 `ensemble`。`12_causal_dml` 单独登记因果估计，因为它估计的是效应，不给出排序。某次运行实际包含哪些模型族和标签，以上方的覆盖情况表为准。本段说明的是设计意图，值得将两者对照，不能假定它们一致。
#
# 有两个预期模型族按设计未纳入训练。本案例没有训练潜在因子模型（第 14 章），因为因子模型旨在分解基本面的横截面差异，而十五分钟频率的微观结构特征不包含这种差异。`tabular_dl` 也未训练，覆盖情况警告会列出这两个模型族。
#
# 本案例考察了四个标签：主标签 `fwd_ret_15m`、方向变体（`fwd_dir_15m`）、较短期限的标签（`fwd_ret_5m`）和较长期限的标签（`fwd_ret_60m`）。两个不同期限的收益率变体都使用了与主标签相同的模型族。`fwd_dir_15m` 只使用 `linear` 和 `gbm`，这两个模型族足以回答主标签改为分类形式后提出的问题。所有跨模型族比较均使用主标签。

# %% [markdown]
# <a id="3-headline-comparative-view"></a>
#
# ## 3. 模型表现比较概览
#
# 在比较模型族之前，我们先建立基线。如果用 66 个微观结构特征做线性回归这样最简单的模型，得到的 IC 为零或负值，就说明在这个频率下，预测问题本身的噪声太大。

# %%
# 线性基线
linear_metrics = all_metrics.filter(pl.col("family") == "linear")
if linear_metrics.height > 0:
    for name in ["ols", "ridge_a0.001", "ridge_a0.01", "ridge", "linear"]:
        baseline = linear_metrics.filter(pl.col("config_name") == name)
        if baseline.height > 0:
            ic = baseline["ic_mean"][0]
            std = baseline["ic_std"][0] if baseline["ic_std"][0] is not None else 0
            # 显示文字：线性基线（`{name}`）：
            print(f"Linear baseline ({name}):")
            # 显示文字：IC 均值：  `{ic:+.4f}`
            # 显示文字：IC 均值：  不可用
            print(f"  IC mean:  {ic:+.4f}" if ic is not None else "  IC mean:  n/a")
            if std > 0:
                # 显示文字：IC 标准差：   `{std:.4f}`
                print(f"  IC std:   {std:.4f}")
                if ic is not None:
                    t_stat = ic / (std / np.sqrt(n_splits))
                    # 显示文字：t 统计量：   `{t_stat:.1f}`（根据 `{n_splits}` 折计算）
                    print(f"  t-stat:   {t_stat:.1f} (across {n_splits} folds)")
                else:
                    # 显示文字：t 统计量：   不可用
                    print("  t-stat:   n/a")
            break

# %%
# 总排名（前 15 名）
# 显示文字：总排名（`{all_metrics.height}` 个模型 × 检查点组合）：
print(f"\nFull ranking ({all_metrics.height} model × checkpoint variants):")
print(
    all_metrics.head(15).select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"])
)

# %% [markdown]
# **如何解读这么小的秩相关系数。** 横截面秩相关系数衡量的是，在同一决策时点，模型预测的股票排序与实际收益率排序之间的相关性。数值接近零，意味着把股票两两比较时，模型判断正确的比例只比随机猜测略高。
#
# 之所以仍然报告这么小的数值，是因为策略会反复依据排序交易。根据主动管理基本定律，信息比率与相关系数和独立押注次数平方根的乘积成正比，因此，在单根 K 线上微不足道的相关性，经过一整年的 K 线也可能累积起来。难点就在于独立性这个条件：对同一批股票连续做出的 15 分钟决策并非独立押注，因此平方根项高估了实际可获得的增益，而且这个乘积也不能说明交易收益能否覆盖成本。
#
# 解读每个模型族的点估计时，要同时看它的区间。只要两个区间重叠，无论点估计如何排序，现有证据都无法区分这两个模型族的表现。
#
# 只有两折时，根据各折得分计算的统计量几乎没有自由度。这里的区间改用每日得分作为分析单位，因此解读结果时应以这些区间为依据。
#
# 因果 DML 不参与这项排名。它的结果存放在 `causal_runs` 表中，报告的是平均处理效应，而非相关系数。

# %% [markdown]
# <a id="how-much-signal-does-each-family-extract"></a>
#
# ### 各模型族提取了多少信号？
#
# 比较采用各模型族的代表模型，既看平均得分，也看各折表现是否一致。只有两折时，这项检验的力度有限，但足以发现最重要的一种情况：如果代表模型的得分在两折之间变号，就根本没有证据表明这种关系稳定。

# %%
# 构建折 × 模型族的 IC 矩阵，优先采用直接读取注册表的快速路径
if fold_metrics.height > 0:
    # 快速路径：从注册表读取各折 IC（无需原始预测值）
    best_keys = best_per_family.select(["family", "config_name", "checkpoint_value"])
    fold_ic_parts = []
    for row in best_keys.iter_rows(named=True):
        mask = (pl.col("family") == row["family"]) & (pl.col("config_name") == row["config_name"])
        cp = row.get("checkpoint_value")
        if cp is not None:
            mask = mask & (pl.col("checkpoint_value") == cp)
        else:
            mask = mask & pl.col("checkpoint_value").is_null()
        part = fold_metrics.filter(mask)
        if part.height > 0:
            model_label = f"{row['family']}/{row['config_name']}"
            ic_col = "ic" if "ic" in part.columns else "ic_mean"
            fold_ic_parts.append(
                part.select(
                    pl.lit(model_label).alias("model_label"),
                    pl.col("fold_id"),
                    pl.col(ic_col).alias("ic_mean"),
                )
            )
    fold_ic = pl.concat(fold_ic_parts) if fold_ic_parts else pl.DataFrame()
else:
    # 慢速路径：根据原始预测值计算
    fold_ic = (
        fold_performance_matrix(best_preds, date_col=DATE_COL)
        if best_preds.height > 0
        else pl.DataFrame()
    )

# %% [markdown]
# <a id="figure-2-fold-by-model-performance-heatmap"></a>
#
# ### 图 2：各模型在各折上的表现热力图

# %%
model_labels, fold_cols, matrix = plot_fold_heatmap(fold_ic)

# %%
# 各模型族的汇总统计量
if fold_ic.height > 0:
    family_stats = (
        fold_ic.group_by("model_label")
        .agg(
            pl.col("ic_mean").mean().alias("mean_ic"),
            pl.col("ic_mean").median().alias("median_ic"),
            pl.col("ic_mean").std().alias("std_ic"),
            pl.col("ic_mean").min().alias("worst_fold"),
            pl.col("ic_mean").max().alias("best_fold"),
            (pl.col("ic_mean") > 0).mean().alias("pct_positive"),
            pl.col("ic_mean").count().alias("n_folds"),
        )
        .sort("mean_ic", descending=True)
    )
    # 显示文字：各模型族表现汇总：
    print("Family performance summary:")
    print(family_stats)

# %% [markdown]
# **如何解读热力图。** 每行代表一个模型族，每列代表一折，颜色深浅表示该族代表模型在这一折上的得分。可以依次检查三项。
#
# 首先，看各折得分的正负号是否一致。如果代表模型在一折上得分为正、另一折上为负，那么无论平均值如何，都没有显示出稳定的关系。
#
# 其次，将同一行内的差异与不同行之间的差异作比较。如果折间差异与模型族间差异一样大，那么模型族的排名反映的就是噪声。
#
# 第三，看哪些模型族缺席。某个模型族没有对应的色块，意味着本案例没有训练它，与训练后发现它表现不佳是两回事。上面的覆盖情况表记录了各模型族属于哪种情况。
#
# 只有两折，上述检查都不足以支持关于折间稳定性的结论。它能发现代表模型得分变号这种明显的失效情形，却不能衡量一致性。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 不同时期的稳定性
#
# 只有 2 个前推验证折，稳定性分析自然受到限制。我们既无法计算有意义的四分位距，也无法识别双峰分布。因此，我们重点看两折给出的模型族排名是否一致，以及是否有任何一折的 IC 为负。

# %% [markdown]
# <a id="figure-3-fold-performance-distribution-by-model-family"></a>
#
# ### 图 3：各模型族在各折上的表现分布

# %%
plot_fold_boxplot(fold_ic)

# %% [markdown]
# 每个模型族只有 2 个数据点，因此箱线图简化为连接两折 IC 的线段。第 1 节的代表模型表列出了各族的代表配置，这里不再逐一列名：代表配置是该族在这个标签上 IC 最高的配置，重新拟合模型后可能会变。
#
# 看这些线段时，重点是正负号，而非数值大小。一个模型族在两折上的 IC 都为正，至少说明两次结果的方向没有矛盾。如果线段跨过零点，两次结果的方向就相反，仅凭两折无法判断哪一边是偶然的。无论哪种情况，**§3 和 §6 中基于每日得分计算的 HAC 置信区间**都能提供更强的证据，因为它们汇集了许多天的结果，而不只是两个时间块。如果不同模型族的这些置信区间重叠，就不能根据线段的位置高低断定谁胜过谁。
#
# **只有 2 折是一项严重限制。** 如果有 8 折（如 ETF 案例），我们就可以区分“表现可靠但优势有限”和“噪声很大但偶尔表现出色”。只有 2 折时，根据各折结果得出的稳定性结论只能用于描述。后续所有判断都依据每日得分的 HAC 置信区间（§3、§6）、共形校准（§7）和因果稳健性检验（§7）。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 除了整体 IC，我们还考察预测的*结构*。有两个重要的诊断问题：
#
# 1. **单调性**：预测得分越高，实际的 15 分钟收益率是否也越高？单调关系可以证实模型具有排序能力。
# 2. **多样性**：不同模型族给出的排序相似还是不同？在信号较弱的 15 分钟频率下，集成模型中各成员的多样性尤其有价值。

# %%
# 计算各模型族最优模型的预测分桶单调性
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    buckets = prediction_bucket_monotonicity(model_preds, N_BUCKETS, DATE_COL)
    if buckets.height > 0:
        bucket_results[family] = buckets

# %% [markdown]
# <a id="figure-4-prediction-bucket-monotonicity"></a>
#
# ### 图 4：预测分桶的单调性

# %%
unconditional_mean = float(best_preds["y_true"].mean()) if best_preds.height > 0 else None
plot_bucket_monotonicity(
    bucket_results, N_BUCKETS, unconditional_mean=unconditional_mean, cost_range=cost_range
)

# %% [markdown]
# 先看单调性图，判断各桶的实际收益是否确实按预测顺序排列，再看图下的组间收益差，判断这种排序是否值得交易。这是两个独立的问题：即使信号排序正确，每根 K 线上对应的价格变动也可能小于一次往返交易的成本。在本案例中，这是常态，算不上失效。
#
# 各柱展示的是每个模型族在主标签上的代表模型，与第 1 节列出的配置相同。柱高由辅助函数计算，而不是在本单元格中设定，因此文字说明不会与图中的数值脱节。
#
# **交易优势与成本之比均低于 1。** 在任何合理的成本假设下，每根 K 线上最高与最低十分位组的收益差都不足以覆盖一次往返交易：2 至 10 个基点的往返成本就会将其完全吞没。
#
# 从年化角度看，这种排序是否值得交易仍有讨论余地，因为组间收益差可以在各个决策时点上复利累积，而成本只在实际交易时发生。每年约有 253 个交易日，每个完整交易日有 20 个决策时点，并非按 9:30 至 16:00 排列会得到的 26 个。`resolve_decision_schedule` 按实际时钟安排该标签每十五分钟一次的决策节奏，参与评分的时间窗口是 10:31 至 15:43。有选择地交易，只在有利的市场状态下对最极端的信号出手，就有可能让组间收益差复利累积，同时只在一部分决策时点支付成本。
#
# 因此，策略需要一条规则来确定哪些决策时点应当跳过。每个时点的交易优势是既定的，策略设计能改变的是要为多少个时点付费。本案例在第 16 章通过决策时点机制具体实现这一点。

# %%
# 预测值之间的两两相关系数
corr_matrix, corr_labels = (
    prediction_correlation_matrix(best_preds, date_col=DATE_COL, entity_col=ENTITY_COL)
    if best_preds.height > 0
    else (np.array([]), [])
)

# %% [markdown]
# <a id="figure-5-prediction-correlation-across-models"></a>
#
# ### 图 5：不同模型预测值之间的相关性

# %%
plot_correlation_matrix(corr_matrix, corr_labels)

# %% [markdown]
# **如何解读相关矩阵。** 每个单元格表示两个模型族的代表模型在同一批数据行上给出的预测值之间的相关系数。它回答了单看得分无法回答的问题：两个排序能力相当的模型，给出的排序是否也相似？
#
# 模型族之间的相关性高，意味着它们发现了相同的结构，将它们组合起来收益不大。相关性低，意味着它们从相同的特征中提取了不同的信息。即使两者不分强弱，组合后的排序也可能比单用任何一个都更稳定。
#
# 低相关本身并不是好消息。两个模型可能各自拟合了噪声的不同部分，因而给出不同的排序；这与两个模型确实捕捉到不同结构，在矩阵上看起来完全一样。要区分这两种情况，得看两者的排序能力在样本外是否都能保持，这正是分折结果和区间所考察的问题。
#
# 按设计，此处不包含因果 DML：它给出效应估计，不会为每一行生成可用来计算相关系数的预测值。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 增加模型复杂度有多大帮助？
#
# 对于记录了检查点的模型，曲线显示验证得分如何随训练推进而变化。如果曲线先升后降，就可以据此找到转折点，超过该点后，额外的模型容量开始用于拟合噪声。数据行数多也无法防止这种情况：如果信号微弱且高度重叠，即使有很多行数据，灵活的模型仍然可以记住噪声。

# %%
# 根据预先计算的指标绘制学习曲线（快速路径）
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
cp_families = (
    cp_data.group_by("family")
    .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
    .filter(pl.col("n_cp") > 1)["family"]
    .to_list()
    if cp_data.height > 0
    else []
)

# 显示文字：有检查点数据的模型族：`{cp_families}`
print(f"Families with checkpoint data: {cp_families}")

# %% [markdown]
# <a id="figure-6-learning-curves"></a>
#
# ### 图 6：学习曲线

# %%
plot_learning_curves(cp_data, cp_families)

# %%
# 通过计算检验模型容量与准确性的关系。GBM 网格将 `num_leaves` 的 7、15、31 和 63 四个取值分别与三种损失函数组合。因此，“增加容量对这个面板有帮助吗”这个问题可以从注册表中找到答案，无需根据胜出配置的名称推断。之所以同时报告两列，是因为它们可能给出不同的结论：最大值是样本中的最佳得分，会随该叶节点数下已评分候选项的增多而升高，而均值描述的是该设置的整体表现。`all_metrics` 的每一行都是一个配置与检查点的组合，因此最大值所取自的样本大小由 `n_scored` 给出，而非 `n_configs`。
_gbm = all_metrics.filter(pl.col("family") == "gbm")
_leaf_summary = (
    _gbm.with_columns(
        pl.col("config_name").str.extract(r"leaves_(\d+)", 1).cast(pl.Int64).alias("num_leaves")
    )
    .drop_nulls("num_leaves")
    .group_by("num_leaves")
    .agg(
        n_configs=pl.col("config_name").n_unique(),
        n_checkpoints=pl.col("checkpoint_value").n_unique(),
        n_scored=pl.len(),
        best_ic=pl.col("ic_mean").max(),
        mean_ic=pl.col("ic_mean").mean(),
    )
    .sort("num_leaves")
)
if _leaf_summary.height:
    # 显示文字：主标签上 GBM 叶节点数与 IC 的关系：
    print("GBM leaf count against IC on the primary label:")
    print(_leaf_summary)
else:
    # 显示文字：没有 GBM 配置在名称中注明叶节点数，已跳过模型容量分析。
    print("No GBM configs carrying a leaf count in their name; capacity read skipped.")

# %% [markdown]
# 对于会输出训练检查点的模型族，学习曲线展示了 IC 在各检查点的变化。上表考察的是曲线无法回答的问题：在这个面板上，增加模型容量究竟有没有帮助？
#
# **对照阅读均值列和最佳值列。** 两列回答的问题不同。如果平均 IC 随叶节点数增加而上升，说明增加容量改善了该设置的整体表现。如果只有最大值上升，原因可能仅仅是叶节点较多的设置有更多已评分候选项可供择优。两列结论不一致时，应以均值为准，因为无论模型族是否具有优势，更大的样本都会产生更大的最大值。这与 §3 对各模型族最大值的分析道理相同。决定这项比较的是 `n_scored`；当它在各个叶节点数下都相等时，各最大值取自同样大小的样本，因此就样本量而言，这一列具有可比性。
#
# 不要把任何一列当作普遍适用于提升法的准则。这里只有一个标签、两折和一个面板，而且每行都做了两层汇总：网格将叶节点数与损失函数交叉组合，每个配置又为每个训练检查点提供一条记录。因此，同一叶节点数对应的单元格，既混合了对容量变化可能反应不同的损失函数，也混合了同一次拟合在不同训练阶段保存的检查点。因此，`n_scored` 等于 `n_configs` 乘以每个配置输出的检查点数，选取最大值时实际搜索的范围也是单看配置数所得到的范围的这么多倍。
#
# **本案例重点考察的集成模型没有选用表中排名第一的配置。** `config/setup.yaml` 中的 `ensemble.max_num_leaves` 设为 31，因此这里的平均预测取 7、15 和 31 个叶节点成员的预测均值，完全排除了 63 个叶节点的成员。这并非忽略了上表的结果：表中按单个配置在一个验证样本上的表现排名，而对经过正则化的成员取平均，是寄希望于在单个最高分配置无法泛化时，整个模型族仍能泛化。第 16 章会在相同条件下对两者进行样本外比较。
#
# `deep_learning/nlinear` 在架构上是近似线性的序列模型，并非深度循环模型。它的最高 IC 来自单个配置，无法据此有意义地比较不同架构的 IC 如何随训练轮次变化。
#
# 曲线本身回答的是过拟合问题。要看的是曲线形状，即它是单调上升后趋于平稳，还是达到峰值后下降；决定答案的不是曲线所处的高低水平。

# %% [markdown]
# <a id="which-features-drive-the-forecasts"></a>
#
# ### 哪些特征驱动预测？
#
# 单次模型拟合得到的特征重要性只代表个例。只有 2 个前推验证折，即使要求特征“反复”显得重要，门槛也不高。我们从 66 个微观结构特征中寻找在两折里都进入前 5 名的特征，以考察哪些特征持续驱动预测。

# %%
# 优先使用从提升模型读取的增益，仅在无法读取提升模型时才使用特征与预测值的相关性。两者是不同的量，后备指标并非前者的简化版本：增益衡量特征在已拟合的 GBM 树中使损失降低了多少，而后备指标是特征与线性模型得分之间的秩相关系数。两者的结果可能完全不同。过去用同一变量存放其中任一个量，结果标题为“特征重要性”的图实际画成了另一项指标。现在将 `IMPORTANCE_
# SOURCE` 写入图标题，以注明实际绘制的指标。
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)
IMPORTANCE_SOURCE = "gbm_gain" if gbm_importance is not None else None

if gbm_importance is None:
    # 后备方法：计算特征与预测值的 IC（各特征与 y_score 的相关系数）
    # 显示文字：没有可读取的 GBM 提升模型。改用特征与预测值的相关系数，这是另一项指标，参见上方注释和图标题。
    print(
        "No readable GBM boosters. Falling back to feature-prediction correlation, which is a "
        "different quantity - see the note above and read the figure title."
    )

    features_path = CASE_DIR / "features" / "financial.parquet"
    if features_path.exists() and best_preds.height > 0:
        features_df = pl.read_parquet(features_path)
        feat_cols = [c for c in features_df.columns if c not in [DATE_COL, ENTITY_COL]]

        # 将最优线性模型的预测值与特征表连接
        linear_preds = best_preds.filter(pl.col("family") == "linear")
        if linear_preds.height > 0:
            # 按预测值的时间戳格式对齐连接两侧的数据。原先的对齐逻辑只处理 `Date` 类型的特征列，遗漏了两个数据框实际存在的两种差异：序列模型路径返回的时间单位是 `us`，而面板写入时用的是另一种单位；经 pandas 往返转换还可能丢失时区。2026-09-09 在冒烟测试流程中实测发现，预测值的时间戳为 `datetime[us, UTC]`，特征的时间戳为不带时区的 `datetime[us]`。连接操作抛出了异常，幸好没有悄无声息地返回零条匹配记录。
            if features_df[DATE_COL].dtype == pl.Date:
                features_df = features_df.with_columns(pl.col(DATE_COL).cast(pl.Datetime("us")))
            features_df = align_join_clock(features_df, linear_preds.schema[DATE_COL], DATE_COL)
            merged = linear_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

            # 按折计算各特征与 y_score 的相关系数
            importance_rows = []
            for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
                fold_data = merged.filter(pl.col("fold_id") == fold)
                for feat in feat_cols:
                    vals = fold_data[[feat, "y_score"]].drop_nulls()
                    if vals.height > 50:
                        from scipy.stats import spearmanr

                        corr, _ = spearmanr(vals[feat].to_numpy(), vals["y_score"].to_numpy())
                        importance_rows.append(
                            {
                                "config_name": "linear",
                                "fold_id": int(fold),
                                "feature": feat,
                                "importance": abs(float(corr)),
                            }
                        )

            if importance_rows:
                gbm_importance = pl.DataFrame(importance_rows)
                # 按折归一化
                gbm_importance = gbm_importance.with_columns(
                    (
                        pl.col("importance")
                        / pl.col("importance").max().over(["config_name", "fold_id"])
                    ).alias("importance_norm")
                )
                # 仅保留排名靠前的特征
                top_features = (
                    gbm_importance.group_by("feature")
                    .agg(pl.col("importance_norm").mean().alias("mean_imp"))
                    .sort("mean_imp", descending=True)
                    .head(TOP_N_FEATURES)["feature"]
                    .to_list()
                )
                gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))
                IMPORTANCE_SOURCE = "linear_correlation"
                # 显示文字：已计算 `{len(top_features)}` 个特征在 `{merged['fold_id'].n_unique()}` 折中与预测值的相关系数
                print(
                    f"Computed feature-prediction correlation for {len(top_features)} features across {merged['fold_id'].n_unique()} folds"
                )

_IMPORTANCE_TITLES = {
    "gbm_gain": "GBM gain: a small feature set stays important across folds",
    "linear_correlation": (
        "FALLBACK - linear model feature correlation, NOT GBM gain: "
        "which features move with the linear score"
    ),
}
if gbm_importance is not None and gbm_importance.height > 0:
    # 显示文字：特征重要性（`{IMPORTANCE_SOURCE}`）：`{gbm_importance['feature'].n_unique()}` 个特征 × `{gbm_importance['fold_id'].n_unique()}` 折
    print(
        f"Feature importance ({IMPORTANCE_SOURCE}): {gbm_importance['feature'].n_unique()} "
        f"features × {gbm_importance['fold_id'].n_unique()} folds"
    )
else:
    # 显示文字：无可用的特征重要性数据。
    print("Feature importance data not available.")

# %% [markdown]
# <a id="figure-7-feature-importance-stability-heatmap"></a>
#
# ### 图 7：特征重要性稳定性热力图

# %%
plot_feature_importance_heatmap(
    gbm_importance,
    TOP_N_FEATURES,
    title=_IMPORTANCE_TITLES.get(IMPORTANCE_SOURCE, "Feature importance across folds"),
)

# %% [markdown]
# **热力图能说明什么，不能说明什么。** 基于增益的重要性反映的是一个特征让已拟合的树减少了多少损失。它既不能说明因果关系，也不能给出预测能力的排名：两个相关特征会分摊增益，因此即使某个特征很重要，也可能因为大部分增益被一个与它极为相似的特征分走而显得不重要。用这张图了解模型依赖哪些特征时，应重点看这种依赖是否在各折中持续存在，而非某一折中的重要性数值。
#
# **日内时间占主导地位，值得注意的是模型使用它的方式。** 面板既提供表示交易时段内时间位置的连续变量（`time_since_open`、`time_to_close`），也提供表示所属时段的二元分桶指标（`is_first_30m`、`is_last_30m`）。模型大量使用前两个连续变量，却几乎不用分桶指标。分桶只能说明一根 K 线是否落在预先指定的窗口内，而连续的时间位置允许树在交易时段内的任意位置分裂，并继续细分，这正是提升集成模型所擅长的。
#
# 开盘和收盘前后几分钟各有其独特的微观结构，这一点已有充分依据：开盘时市场消化隔夜信息，买卖价差较宽，成交量集中；收盘时则有再平衡交易和收盘市价单（MOC）订单流。这张图进一步表明，模型无需分桶就能利用这些特征。
#
# 订单流和流动性特征出现在热力图上，但并未在两折中持续出现。这符合信号分散的解释：没有哪个微观结构特征贡献了大部分增益，哪些特征突出也随窗口而变。这表明信号可能是分散的：没有哪个微观结构特征承载了大部分信号，而日内所处时段会影响哪些特征重要。模型可能在隐式学习“开盘时订单流失衡重要，收盘时买卖价差的变化重要”，但只有 2 折，我们无法证实这一点。

# %% [markdown]
# <a id="6-heterogeneity-labels-horizons-and-regimes"></a>
#
# ## 6. 异质性：标签、预测期限与市场状态
#
# 本节回答两个问题：信号是否随预测期限而变化？模型排名是否取决于日内市场波动状态？两者对 15 分钟频率的策略设计都很重要。

# %% [markdown]
# <a id="multi-label-comparison"></a>
#
# ### 多标签比较
#
# 三个回归标签覆盖不同的预测期限：较短期限的标签（`fwd_ret_5m`）、主标签 `fwd_ret_15m` 和较长期限的标签（`fwd_ret_60m`）。分类变体 `fwd_dir_15m` 使用不同的评分指标，因此不纳入下方的森林图。图中按标签列出各模型族代表模型的得分及其区间。没有运行记录的格子明确标为“未运行”，让覆盖缺口一目了然。

# %%
multi_rows = []
for lbl in REGRESSION_LABELS:
    lbl_metrics = all_labels_metrics.filter(pl.col("label") == lbl)
    for fam in lbl_metrics["family"].unique().to_list():
        fam_data = lbl_metrics.filter(pl.col("family") == fam)
        rank1 = fam_data.sort("ic_mean_daily", descending=True, nulls_last=True).head(1)
        if rank1.height == 0:
            continue
        r = rank1.row(0, named=True)
        if r.get("ic_mean_daily") is None:
            continue
        multi_rows.append(
            {
                "label": lbl,
                "family": fam,
                "config_name": r["config_name"],
                "ic_mean_daily": r["ic_mean_daily"],
                "ic_ci_lo": r.get("ic_ci_lo"),
                "ic_ci_hi": r.get("ic_ci_hi"),
                "ic_t_hac": r.get("ic_t_hac"),
            }
        )

multi_label_df = pl.DataFrame(multi_rows)
multi_label_df

# %%
plot_label_horizon_forest(
    multi_label_df,
    families=["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors", "causal_dml"],
    labels=REGRESSION_LABELS,
    label_display={
        "fwd_ret_5m": "fwd_ret_5m (intra-bar)",
        "fwd_ret_15m": "fwd_ret_15m (one-bar, primary)",
        "fwd_ret_60m": "fwd_ret_60m (four-bar)",
    },
    title="NASDAQ-100 microstructure - highest IC per family × horizon (HAC 95% CI)",
)

# %% [markdown]
# **如何解读不同预测期限的森林图。** 每行对应一个模型族和一个标签期限，标记点表示该族代表模型的得分，横线表示该得分的置信区间。按证据强弱，可以依次从三个角度解读。
#
# 如果横线跨过零点，就意味着在该期限上还无法确定这种关系的正负方向。这比仅仅指出点估计很小更能说明问题，也是每行首先要检查的地方。
#
# 在同一模型族内*纵向*比较各行，可以看出预测期限如何影响我们能检测到的关系。期限越短，预测与结果之间的间隔越短，其间累积的无关波动也越少，因此通常更容易检测出这种关系。但这并不能说明它是否更容易*交易*：期限越短，再平衡越频繁，需要跨越买卖价差的次数也越多。成本分析笔记本要解决的正是这对矛盾。
#
# 在同一期限上*跨模型族*比较各行，是三种解读中证据最弱的一种。如果区间重叠，就无法区分这些模型族的表现，不应把标记点的先后次序当作排名来报告。
#
# 某个格子缺失，意味着该模型族没有在该期限上接受训练，与训练后得分不佳是两回事。覆盖情况表记录了实际运行过哪些模型族。按设计，`causal_dml` 不在其中，因为它估计的是效应，不给出排序。

# %% [markdown]
# <a id="regime-conditioning"></a>
#
# ### 按市场状态进行条件分析
#
# 条件变量是横截面离散度：当股票收益率在横截面上拉开差距时，排序有了更多可区分的对象，微观结构信号判断正确或错误的余地也更大。`regime_conditional_ic` 在每个决策时点计算当时有报价的各只股票实际收益率的标准差，以此衡量离散度，再按离散度中位数将决策时点分为 `high_vol` 和 `low_vol` 两组，分别计算各组的秩 IC。
#
# 按各时间戳的离散度中位数分组，有两个直接后果，都限定了下图所能说明的问题。首先，两组按定义各占一半，所以“一半的决策时点属于高波动组”只是算术结果，并非研究发现。其次，这里按决策时点分类，不按交易日或连续时段分类，因此相邻 K 线可能分属两组。这种分组区分的是收益率分散与集中的横截面，无法识别出策略在身处其中时就能辨认的高波动时期。
#
# 分组使用的是上文载入的抽样时间网格，因此用来分组的是保留时点的离散度中位数，而非所有已评分时点的离散度中位数。

# %%
# 按市场状态计算条件 IC
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_ic = regime_ic.with_columns(pl.lit(family).alias("family"))
        regime_results.append(regime_ic)

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="figure-8-conditional-performance-by-volatility-regime"></a>
#
# ### 图 8：不同市场波动状态下的条件表现

# %%
plot_regime_bars(regime_df)

# %% [markdown]
# 对市场状态的敏感度对日内微观结构策略至关重要。在高波动时期（横截面离散度较大），微观结构信号通常更强：买卖价差扩大，订单流失衡包含更多信息，各股票的收益率分化也更明显。在低波动时期，所有股票走势趋同，微观结构特征区分股票的能力随之减弱。
#
# 如果所有模型族在高波动状态下的 IC 都显著高于低波动状态，策略就有了一个自然的交易时机筛选条件：在市场平静、信噪比最低时减仓。按市场状态筛选，可以避开单根 K 线预期收益不足以覆盖买卖价差的交易，从而有望明显提高扣除成本后的净优势。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构证据与因果证据
#
# 并非所有建模章节都会给出可相互比较的预测得分。第 14 章（潜在因子）提取数据中的结构，第 15 章（因果 DML）估计处理效应。这两类证据需要分别呈现。

# %% [markdown]
# <a id="latent-factors-ch14"></a>
#
# ### 潜在因子（第 14 章）
#
# NASDAQ-100 微观结构案例**没有训练**潜在因子模型。在 15 分钟频率下，这 113 只股票的横截面缺乏因子模型所需的基本面异质性。它们都是美国大盘科技股，微观结构的变化高度相关。对日内微观结构特征应用 PCA 或 CAE，提取到的会是全市场的波动模式，而非可交易的横截面因子。
#
# 书中其他案例的面板覆盖面更广。「美国公司特征」案例声明了 `universe.n_assets: 2500`，「SP500 股票与期权」案例声明了 633 只标的。本案例声明了 115 只股票，其中 113 只既有价格数据，也有预测数据。各案例在 `config/setup.yaml` 中声明的是股票池规模，单次运行的实际覆盖数量可能有所不同，因此这些声明值适合用来比较数量级。例如，「美国公司特征」案例的横截面宽度约为本案例的二十倍，更广的覆盖为潜在因子提供了更丰富的个股间差异可供提取。

# %% [markdown]
# <a id="causal-dml-ch15"></a>
#
# ### 因果 DML（第 15 章）
#
# 因果结果存放在专用的 `causal_runs` 表中（与 `prediction_metrics` 分开）。因果 DML 估计微观结构处理变量对下一根 K 线收益率的**平均处理效应**，同时给出 HAC 稳健标准误并进行反驳检验。它不为横截面中的各项资产生成预测得分，因此报告的是 ATE/SE/p_HAC，而非 IC。
#
# 处理变量为 `signed_vol_share`（当前 K 线的带符号成交量占比），混杂变量为 `rel_spread_close`、`rv_5m`、`r1m`。隔离期为 **16 个周期**，在这个一分钟面板上即十六分钟。其长度取自 `labels.buffer`（`16min`），而处理变量自身的构造窗口只有一根 K 线。`causal_runs.embargo` 记录本次运行实际使用的隔离期，`12_causal_dml` 说明这样选择的理由。

# %%
# `causal_runs` 以 `causal_hash` 为键。这个标识涵盖折划分与安慰剂检验的设计、随机种子、预测期限、行数上限和开发期截止点，但不包含标签。因此，只要改变设计再运行因果分析笔记本，就会为同一标签写入*第二条*记录，原记录仍然保留。对全表执行 `ORDER BY label` 就会列出两个估计值，却无法据此区分它们。`CausalResult.one` 解析给定标签当前唯一有效的标识，如果注册表存在歧义就拒绝读取，不会任选其一。本节采用这种读取方式，对已被取代的记录只计数，不展示。
import sqlite3 as _sqlite3

DECLARED_LABELS = [PRIMARY_LABEL, *[lbl for lbl in REGRESSION_LABELS if lbl != PRIMARY_LABEL]]

with _sqlite3.connect(CASE_DIR / "run_log" / "registry.db") as _con:
    _recorded = _con.execute("SELECT count(*) FROM causal_runs").fetchone()[0]
    _attempted = {r[0] for r in _con.execute("SELECT DISTINCT label FROM causal_runs")}

_causal_rows = []
_unresolved = {}
for _label in [lbl for lbl in DECLARED_LABELS if lbl in _attempted]:
    try:
        _result = CausalResult.one(study, label=_label, execution_tier="canonical")
    except ValueError as _exc:
        _unresolved[_label] = str(_exc)
        continue
    _causal_rows.append(
        {
            "label": _label,
            "causal_hash": _result.hash[:12],
            "dml_effect": _result.metrics["dml_effect"],
            "dml_se_hac": _result.metrics["dml_se_hac"],
            "p_value_hac": _result.metrics["p_value_hac"],
            "naive_effect": _result.metrics["naive_effect"],
            "confounding_bias_pct": _result.metrics["confounding_bias_pct"],
            "refutation_p": _result.metrics["refutation_p"],
            "n_obs": _result.metrics["n_obs"],
        }
    )

causal_df = pl.DataFrame(_causal_rows).sort("label") if _causal_rows else pl.DataFrame()
# 显示文字：以 signed_vol_share 为处理变量的因果 DML：
print("Causal DML on signed_vol_share:")
# 显示文字：具有当前有效因果标识的标签数：`{causal_df.height}`（共运行 `{len(_attempted)}` 个标签）
print(f"labels carrying a current causal identity: {causal_df.height} of {len(_attempted)} run")
# 显示文字：表中另有已被取代的记录数：`{_recorded - causal_df.height}`
print(f"superseded rows also in the table: {_recorded - causal_df.height}")
print(causal_df)
for _label, _why in _unresolved.items():
    print(f"unresolved: {_label}: {_why}")

# %% [markdown]
# **如何解读因果估计结果。** 每行给出一个平均处理效应估计值，即调整混杂变量后，`signed_vol_share` 每变化一个单位，结果变量平均变化多少。这一行能支持什么结论，取决于其中四列。
#
# 对照未经调整和调整后的效应，可以看出调整起了什么作用。如果调整后的效应较小，说明原始关联有一部分来自混杂变量。如果调整后的效应较大，则说明混杂变量掩盖了部分关联。两个方向都有信息价值。无论哪个方向，只要差距很大，就应先检查辅助模型，再判断结果是否可信。
#
# Newey-West p 值和置换 p 值回答的问题不同，两者经常给出不一致的结果，`12_causal_dml` 对此有详细说明。两者不一致时，应对参数检验的 p 值持保留态度。
#
# **目前，`refutation_p` 所对应的检验无法否决这一估计，因此不能据此认定估计已通过检验。** 置换反驳检验在块内打乱处理变量，块长至少要覆盖估计所依赖的自相关持续时间，否则打乱操作恰好会破坏安慰剂检验本应保留的结构。目前块长取自标签缓冲期，而非处理变量自身的窗口。`signed_vol_share` 没有声明窗口，因此块长并非根据它需要覆盖的时间范围确定。这样构造的反驳检验必然通过。`us_firm_characteristics` 用自己的处理变量测出了这种做法的结果：整个安慰剂分布都高于观测到的效应，相距达多个标准差，因此反驳检验返回的 p 值为一。一个不可能包含真值的安慰剂分布无法为真值提供证据。
# 在处理变量声明其窗口之前，这一列的结果应视为尚无定论。
#
# 效应按处理变量每变化一个单位来衡量，不同标签或案例之间的处理单位并不可比。即使效应的绝对值看起来极小，乘以各股票间实际观测到的 `signed_vol_share` 变动幅度后，其影响可能重要，也可能依然很小。策略笔记本会计算这个乘积，并计入据此交易的成本。
#
# 这些结果与上文的相关系数不可比。它们估计干预单个特征的效应，而秩相关系数衡量的是，综合所有特征得出的排序在多大程度上能预测收益率排序。

# %% [markdown]
# <a id="calibration-are-prediction-intervals-honest"></a>
#
# ### 校准：预测区间能达到标称覆盖率吗？
#
# IC 点估计告诉我们排序平均而言是否正确，却不能说明模型对*不确定性*的估计是否校准得当。在声明使用 `conformal_weighted` 配置器的八个案例中，该配置器用这里测量的区间宽度确定头寸规模。本案例没有声明使用它：这里的 `backtest.sweep.allocators` 包括 `equal_weight`、`score_weighted` 和 `inverse_vol`，因此下面的诊断仅描述模型，下游没有环节使用其结果。区间按股票分别校准，使用截至 `t - h` 已知的全部绝对残差，其中 `h` 是以数据步数表示的标签期限。如果某只股票自身的残差太少，就改用汇总所有股票残差所得的分位数。某次决策的绝对残差落在区间半宽以内，就算被区间覆盖。`n_uncalibrated` 统计未满足预热要求的决策次数，所有覆盖率统计均不包含这些决策。
#
# 经验覆盖率明显低于标称水平，说明对残差尺度的估计过于自信：与训练时的离散程度所暗示的情况相比，模型出现较大误差的频率更高。报告的宽度以相应实际收益率的标准差为单位，因此收益率尺度不同的模型族也可以比较。在覆盖率相同时，宽度越小，区间越紧，也越有用。
#
# 这项诊断衡量残差的离散程度，并不保证覆盖率。分割共形预测的有限样本覆盖率保证（Vovk et al., 2005; Lei et al., 2018）要求校准得分与评估得分具有可交换性。收益率残差不满足这一条件：它们存在序列依赖，离散程度也随市场状态变化。因此，标称水平在这里是校准程序力求达到的目标，并非它实际达到的水平。在配置器参数扫描中，该配置器将宽度作为波动率估计，从不读取覆盖率水平。因此，即使区间校准有误，头寸规模计算使用的也是它的尺度，而非概率。完整的共形预测工具（CQR、ACI）见第 12 章 §12.6 / `12_gradient_boosting/11_conformal_gbm`。
#
# 每行列出一个模型族在主标签上 IC 最高的配置。这里采用模型层面的排名，因为运行这项诊断时，还没有回测结果可供排名。后续筛选流程的每个阶段都按验证期回测的夏普比率排名。

# %%
conformal_df = conformal_coverage_diagnostic(CASE_STUDY, label=PRIMARY_LABEL)
conformal_df

# %%
if conformal_df.height > 0:
    pivot = conformal_df.pivot(
        on="nominal_level",
        index=["family", "config_name"],
        values=["empirical_coverage", "mean_interval_width_frac_std"],
    )
    # 显示文字：标称覆盖率为 80/90/95% 时的经验覆盖率和区间宽度（× 收益率标准差）：
    print("Empirical coverage and width (× std of returns) at 80/90/95% nominal:")
    print(pivot)

# %% [markdown]
# **如何解读覆盖率表。** 重点看两列，其中一项不达标，另一项仍可能达标。
#
# 将经验覆盖率与标称覆盖率对照，即可检查校准情况。对于用该宽度确定头寸规模的所有决策，实际残差落入区间的比例应大致等于给定的置信水平。覆盖率明显低于标称水平，说明模型的信心超过了实际命中率；高于标称水平，则说明区间宽于所需。
#
# **覆盖率能说明头寸规模的哪些问题，又有哪些是它说明不了的？** `conformal_weighted` 在每个时间戳分别对多头和空头一侧的 `1/width` 归一化。如果所有宽度都按相同比例偏小，误差会在相除时抵消，各头寸的权重都不变。覆盖率反映的是残差的尺度，而影响投资组合的只有各股票区间宽度之间的*差异*。因此，覆盖率系统性不足说明不确定性估计偏乐观，不能据此断定某个具体头寸过大。表中也没有检验这些宽度能否正确排列不同股票的相对风险。应把它作为残差尺度的诊断来解读。
#
# 用标准差衡量的宽度说明，达到该覆盖率需要多宽的区间。若区间必须横跨收益率分布的多个标准差才能达到标称覆盖率，覆盖率虽名副其实，区间提供的信息却很少。两列应结合起来描述残差尺度：在多大的宽度下达到了怎样的覆盖率。配置器只使用各股票之间的宽度差异，而这两列都没有衡量这种差异，因此都不能判定某个模型族能否用这些宽度确定头寸规模。
#
# 一个模型族即使排序表现很好，覆盖率也可能严重不足。排序只取决于预测值的先后顺序，覆盖率则取决于某只股票过去的残差尺度是否仍适用于本次头寸决策。覆盖率不足可能是因为残差尺度在后续时期发生变化，也可能源于有限样本波动、残差之间存在依赖，或某些股票使用汇总残差的备用估计而非自身历史数据来确定头寸规模。这张表无法区分这些原因。因此，在用区间宽度确定头寸规模之前，要先考察宽度在股票横截面上的分布。覆盖率不足并不能说明排序有问题，排序本身不受影响。

# %% [markdown]
# <a id="8-pre-backtest-judgment-and-handoff"></a>
#
# ## 8. 回测前的判断与衔接
#
# 下面按模型族汇总回测所依赖的证据：代表模型的得分及其区间、在不同折中的表现，以及预测区间是否校准得当。两个折提供的时间维度证据很少，因此这份汇总仅描述测量结果，不作推荐。

# %%
synthesis_rows = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    ic_mean = row["ic_mean"]
    ic_std_val = row.get("ic_std") or 0

    label_key = f"{family}/{config}"
    fam_folds = (
        fold_ic.filter(pl.col("model_label") == label_key) if fold_ic.height > 0 else pl.DataFrame()
    )

    if fam_folds.height > 0:
        fold_ics = fam_folds["ic_mean"].to_numpy()
        median_ic = float(np.median(fold_ics))
        std_ic = float(np.std(fold_ics))
        pct_pos = float((fold_ics > 0).mean())
        worst = float(np.min(fold_ics))
    else:
        median_ic, std_ic, pct_pos, worst = (
            ic_mean,
            ic_std_val,
            (1.0 if ic_mean > 0 else 0.0),
            ic_mean,
        )

    spread = 0.0
    if family in bucket_results:
        b = bucket_results[family]
        if b.height >= 2:
            spread = (
                b.filter(pl.col("bucket") == N_BUCKETS)["mean_return"][0]
                - b.filter(pl.col("bucket") == 1)["mean_return"][0]
            )

    if median_ic > 0 and pct_pos > 0.6 and spread > 0:
        ci_tier = "excludes_zero_or_positive_pct>0.6"
    elif ic_mean > 0:
        ci_tier = "positive_mean_only"
    else:
        ci_tier = "below_credibility"

    synthesis_rows.append(
        {
            "family": family,
            "config": config,
            "ic_mean": round(ic_mean, 4),
            "ic_median": round(median_ic, 4),
            "ic_std": round(std_ic, 4),
            "pct_positive": round(pct_pos, 2),
            "worst_fold": round(worst, 4),
            "spread_bps": round(spread * 10000, 1),
            "ci_tier": ci_tier,
        }
    )

synthesis = pl.DataFrame(synthesis_rows).sort("ic_mean", descending=True)
# 显示文字：汇总表：
print("Synthesis Table:")
print(synthesis)

# %% [markdown]
# <a id="how-to-read-the-synthesis-table"></a>
#
# ### 如何解读汇总表
#
# 每个模型族占一行，汇集前面各节分别衡量的结果：代表模型的得分及其区间、各折表现、最高与最低十分位组的收益率之差，以及预测区间的校准情况。应逐行横向阅读，不能只沿着某一列比较，因为模型族要可用，必须同时满足其中几项条件，而各项条件可以独立失效。
#
# 如果不同行的区间重叠，现有证据就无法区分相应模型族的优劣，不应将点估计的先后顺序报告为排名。只有两个折时，各折得分能为稳定性提供的证据很弱，列出它们是为了发现符号是否反转，而非衡量一致性。
#
# 对于单看得分表现良好的模型族，校准列提示了使用条件，并不直接否定其可用性。即使预测区间未能保持标称覆盖率，仍可以根据模型的排序交易。能否根据这些宽度确定头寸规模，则是覆盖率列回答不了的问题，因为 `conformal_weighted` 使用的是各股票宽度的横截面差异，而覆盖率衡量的是宽度的尺度。先衡量这种横截面差异，再据此确定头寸规模。
#
# 因果结果单独报告，从不纳入本表。这些结果估计的是某个特征的效应，不预测收益率。
#
# <a id="the-decay-question-this-table-cannot-answer"></a>
#
# ### 这张表无法回答的信号衰减问题
#
# 这里的每项得分都假设，在一个决策时点作出的预测会在下一个决策时点付诸交易。两个时点之间还要完成信号计算、投资组合构建和订单路由。如果预测关系在这段时间内减弱，实际可获得的优势就小于测量值。在这样的预测期限下，优势稍有衰减，就可能不足以覆盖交易成本。验证得分无法衡量这个差距，但可以通过比较两次回测来衡量：一次在预定时刻成交，另一次晚一分钟成交。
#
# <a id="forecast-representation"></a>
#
# ### 预测结果的使用形式
#
# 回测按以下方式使用预测结果：
#
# - **按排名选股**：在每个决策时点按得分排序，对排名最高和最低的股票分别建立等量的多头和空头头寸，使头寸反映股票的相对排序，而非市场方向。
# - **市场状态筛选**：只在横截面离散度足够大、值得按排序交易时出手。当股票之间的预测收益差小于换仓成本时，无论排序多么准确，按排序交易都会亏损。
# - **模型集成**：对排序有分歧的模型族取平均，可以降低组合排序的方差。它不会增强排序信号，其主要价值在于防范单个模型族校准失准，而非创造交易优势。
#
# <a id="what-this-analysis-does-not-tell-us"></a>
#
# ### 本分析无法回答的问题
#
# - **执行可行性**：对 113 只股票每 15 分钟再平衡一次，需要机构级交易执行基础设施。同时交易最高和最低十分位组的股票，造成的市场冲击可能超过预测优势。
# - **信号衰减**：我们假设在下一根 K 线执行交易。任何延迟都会使表现按几何级数衰减。
# - **策略容量**：即便是 NASDAQ-100 股票，单根 K 线内的日内流动性也有限。规模为 \$10M 的策略可能面临显著的市场冲击，规模为 \$100M 的策略几乎肯定会遇到这种情况。
# - **幸存者偏差**：这 115 只股票是根据 NASDAQ-100 成分股资格回溯选出的。
# - **2 折的局限**：这是最重要的限制。2020--2021 是一段非常时期（新冠疫情、散户交易热潮、迷因股行情）。这些模式在正常市场中能否持续，目前尚不清楚。
#
# **下一步**：`14_backtest.py` 模拟策略交易，`15_portfolio_management.py` 确定头寸规模，`20_strategy_analysis.py` 给出端到端结果。

# %% [markdown] tags=["results"]
# <a id="what-the-comparison-found-on-this-run"></a>
#
# ### 本次运行的比较结果
#
# 下面列出主标签上覆盖完整评估期的各模型族代表及其 HAC 区间、不同标签期限下的同一指标，以及因果估计结果。因果结果是效应估计值，与上面各行的相关系数不可比。

# %%
_ci_cols = [c for c in ("ic_ci_lo", "ic_ci_hi") if c in best_per_family.columns]
# 显示文字：各模型族在 `{PRIMARY_LABEL}` 上的代表模型（仅限覆盖完整评估期的预测集）：
print(f"Representative per family on {PRIMARY_LABEL} (full coverage only):")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", *_ci_cols]))

# %%
if "ic_n_days" in all_labels_metrics.columns:
    _horizon = (
        all_labels_metrics.filter(pl.col("family").is_in(["linear", "gbm", "deep_learning"]))
        .group_by(["label", "family"])
        .agg(pl.col("ic_mean").max().alias("highest_ic"), pl.len().alias("sets"))
        .sort(["family", "label"])
    )
    # 显示文字：各标签和模型族组合在注册表中的最高得分：
    print("\nHighest registered score by label and family:")
    print(_horizon)

# %%
if causal_df.height > 0:
    # 显示文字：因果估计结果（平均处理效应，非相关系数）：
    print("\nCausal rows (average treatment effects, not correlations):")
    print(causal_df)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **只比较在同一时期内测得的结果。** 如果一个预测集参与评分的决策日少于其他预测集，它的得分就衡量了不同的时期，不能当作同一指标的较弱表现。在任何比较之前，先将代表模型限定为覆盖完整评估期的模型，排名才有意义。这也是最可能改变领先配置的一项检查。
#
# 2. **模型族的代表也由其检查点界定。** 同一配置的两个检查点对应两个模型。按配置名称将它们合并为一行，会让统计量所依据的折数翻倍，报告的也就成了两次不同拟合结果的平均值。
#
# 3. **相关性强弱与区间宽度回答的是不同的问题。** 点估计说明哪种排序在当前样本上更好，区间则说明样本在多大程度上支持这一优劣次序。只有两个前推验证折时，区间相当宽，区间重叠意味着证据无法区分优劣，不宜解读为排名接近。
#
# 4. **共形覆盖率反映残差尺度能否沿用到后期，不能衡量排序准确性。** 模型即使排序良好，其区间在样本外仍可能达不到标称覆盖率，因为训练时学到的残差尺度可能不再适用于后续窗口。这两项诊断相互独立，准备依赖模型的哪项能力，就必须通过相应的诊断。
#
# 5. **因果效应不同于预测得分。** `causal_runs` 中的记录估计某个特征的变化会给结果带来怎样的影响。它们与秩相关系数没有共同的尺度，回答的问题也不同，因此既不参与预测排名，也不计入模型族覆盖情况。
#
# **已知局限**：2020-2021 期间只有两个前推验证折，独立窗口很少，且这段时间的市场环境异常，因此依据各折表现得出的稳定性结论只是初步判断。逐行诊断使用抽稀后的决策时点网格，其标准误大于注册表中得分的标准误。股票池按各历史时点的 NASDAQ-100 成分股构建，横截面集中于大盘科技股，覆盖范围有限。
#
# **下一步**：`14_backtest.py` 将这些预测用于模拟日内交易。
