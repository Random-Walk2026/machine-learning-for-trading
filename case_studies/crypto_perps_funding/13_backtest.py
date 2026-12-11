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
# <a id="crypto-perpetuals-the-baseline-that-turns-a-ranking-into-a-book"></a>
#
# # 加密货币永续合约：将排名转化为持仓组合的基线
#
# 前面的模型笔记本给出了排名。每隔八小时，到了资金费结算时点，每个配置都会给当时可见的合约打分并排序。排名本身还不是投资组合。到目前为止，我们还不知道按排名持仓能获得多少收益。
#
# 本笔记本根据排名构建最简单的投资组合，并对其进行回测。**入场规则**将某个时点的评分转化为一组头寸，例如做多得分最高的五份合约，做空得分最低的五份合约，再为每个头寸分配相同的权重。这里有意采用等权配置。它是唯一不会自行引入额外信息的仓位分配方式，因此，两个配置在这里的表现差异完全来自排名差异。到 [`14_portfolio_management`](14_portfolio_management.ipynb) 才开始改变仓位分配方式。
#
# **本案例研究的出发点就是资金费，资金费在回测运行过程中结算。** 永续期货没有到期日，因此没有交割日迫使期货价格向现货价格收敛。交易所改用**资金费率**机制：每隔八小时，多头向空头支付一笔资金费，金额与永续合约价格和指数之间的价差成正比；价差为负时，支付方向反转。无论价格如何变动，持仓者都会收到或付出这笔现金流。即使对价格走势判断错误，头寸仍可能带来收入。因此，只计价格变动的权益曲线衡量的是另一个量，不能代表永续合约头寸的收益。每到一个结算时点，回测程序先按官方费率对进入该时点时已有的头寸结算资金费，再处理同一时点的任何成交。所用费率也是回测结果标识的一部分。
#
# **这里不做筛选。** 每个已声明的配置都有一份基线结果，所有结果都会登记，各配置的相对排名在 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 中读取。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 针对一个策略，说明何时决策、何时成交、持仓多久、何时允许再次决策，并核对这四项是否与构建标签时采用的期限一致。
# - 解释为什么在仅有十九份合约的交易范围内，无法执行多空两侧各需十份合约的规则，并查明共用的筛选器剔除了已声明网格中的哪些成员。
# - 用同一条入场规则回测已冻结预测总体的每个成员，并将每项结果连同产生该结果的资金费结算记录一并登记。
# - 理解等权回测的作用是为后续各种仓位、成本和风险方案提供比较基准，而非作为一个独立候选方案。
#
# **本书参考章节**：第 16 章（策略模拟）。
#
# **前置条件**：从 [`06_linear`](06_linear.ipynb) 到 [`10_dl_tcn`](10_dl_tcn.ipynb) 的模型笔记本均已登记各自完整的验证集预测总体。
#
# **写入内容**：针对每个预测集与入场规则的组合，将一项 `stage='signal'` 回测写入 `run_log/registry.db`。按入场规则各归为一个不可变总体，按标签各归为一个候选集。[`14_portfolio_management`](14_portfolio_management.ipynb) 读取这些候选集。

# %%
# 中文说明
# 对每个已声明的加密货币永续合约预测集运行等权基线回测。
"""Run the equal-weight baseline for every declared crypto perpetuals prediction set."""

from datetime import UTC, timedelta

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    freeze_official_model_population,
    preview_prediction_candidates,
)
from case_studies.research import (
    CandidateSet,
    Result,
    candidate_set_supersedes,
    open_study,
    population_supersedes,
    run_backtests,
)
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    get_rebalance_step,
    load_backtest_prices_for,
)
from case_studies.utils.coverage import CoverageError, check_prediction_coverage
from case_studies.utils.sweep_config import get_entry_schemes_for
from utils.artifact_specs import load_setup_config
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v1"
# 如果本次运行要替换 `crypto-validation-predictions-v1` 的某一代，这里指定被替换的那一代。
# 若沿用已有总体的名称却更改了成员，系统会拒绝重新声明，除非本次运行指明要替换哪一代。
# 各模型笔记本都接受同一参数，本笔记本汇总它们的输出，发布整个案例的清单。
# 首次运行时留空，成员未变的重跑也留空。
# 如遭拒绝，提示信息会给出应填在这里的哈希值。
SUPERSEDES_POPULATION: str = ""
# 基线遍历为每个（标签，入场规则）组合发布一个总体，因此，若一次运行更改了这些总体，就无法像处理模型总体那样，用单个值指明各自要替换的代次。
# 这里以总体名称为键，每项都声明为 `live`，而非哈希值：本次运行要在每个名称当前发布的那一代上继续推进。
# 这一意图属于运行本身，不会过时；写入的哈希值却是常量，而它所指的注册表当前值在每次发布时都会更新。
# 如果某个名称尚无已发布的代次，就不会解析出前代，此时会发布第一代，所以列全十二个名称也无妨。
SUPERSEDES_BACKTESTS: dict[str, str] = {
    "crypto-signal-fwd_ret_8h-ew_top3-v1": "live",
    "crypto-signal-fwd_ret_8h-ew_top5-v1": "live",
    "crypto-signal-fwd_ret_8h-quintile_ls-v1": "live",
    "crypto-signal-fwd_ret_24h-ew_top3-v1": "live",
    "crypto-signal-fwd_ret_24h-ew_top5-v1": "live",
    "crypto-signal-fwd_ret_24h-quintile_ls-v1": "live",
    "crypto-signal-fwd_dir_8h-ew_top3-v1": "live",
    "crypto-signal-fwd_dir_8h-ew_top5-v1": "live",
    "crypto-signal-fwd_dir_8h-quintile_ls-v1": "live",
    "crypto-signal-fwd_dir_8h_3c-ew_top3-v1": "live",
    "crypto-signal-fwd_dir_8h_3c-ew_top5-v1": "live",
    "crypto-signal-fwd_dir_8h_3c-quintile_ls-v1": "live",
}
# 缩小规模的上游运行实际拟合了哪些折。正式运行时留空，届时会对照 `config/setup.yaml` 声明的每一折进行检查。
# 预览若只选取部分折，其余各折自然没有数据行，下方的覆盖检查就会把范围缩小本身误报为预测集不完整。
# 因此，本次运行明确列出已声明的折子集，检查时仍以 setup.yaml 中的窗口为准，而非以数据框碰巧包含的内容为准。
PREVIEW_FOLDS: list[int] = []
# 每个标签交给下游的候选集是第三类分代管理的命名对象，每个标签对应一个名称。
# 取键和声明的方式与前面相同，原因也相同。
SUPERSEDES_CANDIDATES: dict[str, str] = {
    "crypto-signal-fwd_ret_8h": "live",
    "crypto-signal-fwd_ret_24h": "live",
    "crypto-signal-fwd_dir_8h": "live",
    "crypto-signal-fwd_dir_8h_3c": "live",
}
# 预览运行对每个标签回测多少个预测集。预览读取其模型笔记本写入自身工作区的预测，目的是验证整条流程能否跑通，无须证明遍历范围有多广。
# 因此，这里设置数量上限，而不直接采用缩小拟合规模后碰巧留下的全部预测集。
# 只有预览运行才读取此参数。正式运行只回测已声明的总体。
PREVIEW_MAX_PREDICTIONS = 4

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
setup = load_setup_config("crypto_perps_funding")
labels = list(LABELS) if LABELS else list(ALL_LABELS)

# %% [markdown]
# <a id="1-the-population-this-notebook-backtests"></a>
#
# ## 1. 本笔记本回测的总体
#
# **总体**是一份有名称、不可变的结果清单，在产生这些结果的工作开始前就已列定。每个模型笔记本都发布了一份这样的清单。下方的调用根据各模型的训练配置重新推导出整个案例的完整清单，并以统一名称登记。这样，后续工作便以事先的声明为依据，而不会取决于注册表中碰巧有哪些内容。如果某个配置已经声明却没有记录，或者有记录却不完整，往下第二个单元格的检查就会在这里报错，避免在不知情的情况下对缩水后的集合生成基线。
#
# 冻结总体是正式运行中的步骤。在私有工作区执行预览时，回测使用预览所用的模型笔记本写入该工作区的预测，既不读取已发布的总体，也不重新声明它。

# %%
CANONICAL_RUN = EXECUTION_TIER == "canonical"
if PREVIEW_FOLDS and CANONICAL_RUN:
    raise ValueError(
        "PREVIEW_FOLDS narrows the coverage gate and a canonical run may not narrow it: "
        "the published prediction sets must cover every fold setup.yaml declares"
    )
if CANONICAL_RUN:
    prediction_population = freeze_official_model_population(
        study, supersedes=SUPERSEDES_POPULATION or None
    )
    # 显示文字：已声明总体 `{prediction_population.name}`：`{len(prediction_population.members)}` 个预测集
    print(
        f"declared population {prediction_population.name}: "
        f"{len(prediction_population.members)} prediction sets"
    )

# %% [markdown]
# 回测的对象是目录中的成员。在正式运行中，目录取自**读回的已声明总体**，而不是对注册表按条件筛选出来的结果。这一区别正是冻结总体的意义：查询会返回符合一组条件的所有登记记录，而注册表不可变，因此，被替换的旧一代记录仍然存在，状态也仍是 `complete`。按 `split`、`label` 和 `complete` 筛选，便会同时得到两代记录。如果将两代一并遍历，就会把已退役的标识与当前有效的标识放在一起排名，胜出者无论来自哪一代，都会进入后续各阶段。读回总体就不会出现这种情况，因为它是一份在本笔记本运行前就已声明的固定哈希值清单。
#
# 另一项配套检查是核对成员。如果某个已声明成员在注册表中没有记录，说明总体列出了模型笔记本从未生成的结果。此时必须报错，以免实际参与基线回测的集合在不知情的情况下缩水。

# %% tags=["results"]
if CANONICAL_RUN:
    declared = list(prediction_population.members)
    catalog = (
        study.predictions.table()
        .filter(pl.col("prediction_hash").is_in(declared))
        .filter(pl.col("label").is_in(labels))
    )
    # 按声明逐一检查每个成员在注册表中是否都有记录，核对范围以声明为准，不以目录为准。
    # 目录只保留所请求的标签。若以它为准，缩小运行范围时，其他标签的成员就会被误报为缺失。
    # 反过来，若在缩小范围时关闭检查，所请求标签的成员真的缺失时又不会报警，而这正是检查要发现的问题。
    # 按声明核对，在两种运行范围下都成立，因为总体中凡是没有登记记录的成员，都是声明中列出、模型笔记本却未生成的结果。
    registered = set(
        study.predictions.table()
        .filter(pl.col("prediction_hash").is_in(declared))
        .get_column("prediction_hash")
        .to_list()
    )
    absent = set(declared) - registered
    if absent:
        raise RuntimeError(
            f"{len(absent)} declared population members have no registry row, "
            f"first {sorted(absent)[0]}"
        )
    if catalog.filter(pl.col("split") != "validation").height:
        raise RuntimeError("the declared model population contains a non-validation member")
else:
    catalog = preview_prediction_candidates(study, labels=labels, limit=PREVIEW_MAX_PREDICTIONS)
if catalog.is_empty():
    raise RuntimeError("no validation prediction sets to backtest")

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("the validation prediction catalog contains incomplete members")
if catalog.get_column("identity_status").n_unique() != 1:
    raise RuntimeError("the validation prediction catalog mixes identity versions")

catalog.group_by("family", "label").agg(
    configurations=pl.col("config_name").n_unique(),
    prediction_sets=pl.len(),
    checkpoints=pl.col("checkpoint_value").n_unique(),
).sort("family", "label")

# %% [markdown]
# 梯度提升产生的预测集远多于配置数，因为每个提升模型在自身训练过程中的十个节点都要接受评分。回测时，每个检查点都作为一个独立配置处理，而非同一配置的一个变体。线性模型一次拟合只有一个状态，因此每个配置只产生一个预测集。
#
# <a id="2-the-decision-clock"></a>
#
# ## 2. 决策时钟
#
# 一笔交易由四项时间安排界定。只有它们与拟合模型所用的标签一致，回测才有意义。本案例在 `config/setup.yaml` 的 `decision` 配置块中声明了这四项安排：
#
# - **信息截止时点**取资金费结算前的快照。计算特征严格限于结算前已经可以观测到的数据，因此，模型读到的所有信息都早于本次交易所围绕的那笔资金费收付。
# - **成交**发生在资金费结算时点。引擎在当前这根 K 线上执行交易，不推迟到下一根，这样计收资金费所依据的头寸就是决策要求的头寸。
# - **持有期**等于标签本身的期限：三个八小时标签的持有期均为八小时，`fwd_ret_24h` 为二十四小时。
# - **下一次决策**在一个*再平衡步长*之后进行。步长以八小时资金费结算周期为单位，用来防止持有期重叠。对于二十四小时的头寸，如果在下一次结算时就重新决策，第二笔交易便会落入第一笔的持仓窗口。因此，`fwd_ret_24h` 每次前进三个时段，八小时标签每次前进一个时段。
#
# 下方单元格从预测集中读取决策时间，在面板的结算索引上逐一定位，并报告相邻决策之间的间隔。
#
# **这里只报告间隔，不据此判定对错，因为它能判断的唯一一项并不值得设为断言。** 要求推进的距离恰好等于 `step`，就会同时排除两个方向的偏差。其中一种不可能出现，另一种不该由本单元格判断：
#
# - *间隔小于 `step`* 会使结果失真，因为两个持有期重叠的头寸会把同一段收益算两次。但这里不可能出现这种情况。`decision_timeline` 返回不重复的 (fold, timestamp) 对，因此每折内的时段编号都是严格递增的整数。无论模型如何预测，第 *i* 个与第 *i + step* 个时段的编号之差都至少为 `step`。引擎是否遵循收到的步长，取决于使用 `get_rebalance_step` 返回值的代码，与写入预测时使用了哪些键无关，本单元格无法观察到这一点。
# - 排除*间隔大于 `step`* 的情况，相当于断言该模型族在面板包含的每个结算时点都做了预测。这属于完整性问题，上一单元格才是检查它的合适位置。对整整一个模型族而言，这一断言按其构造就不成立，下下段会说明原因。
#
# **相隔一步，按面板自身的时钟计算，并不一定是日历时间相隔八小时。** 面板连续时，两种读数一致；只有面板中断时，两者才会有差异。本案例的面板就有中断：由于溢价指数数据源中断，`features/financial.parquet` 从 2021-08-27 起有一段长达 57 天的缺口。按面板的结算索引而非日历来定位决策，还可以拒绝落在面板根本不含的时间戳上的决策。遇到这种情况，`holding_slots` 会在度量间隔之前就抛出异常。
#
# **本单元格有意不要求面板中的每个结算时点都有决策。** 序列模型只能在历史数据足以覆盖整个回看窗口，且窗口内的观测足够密集、可以作为一个窗口读取时做出预测。因此，一折内并非每个 (entity, date) 都是合格的键。`deep_learning.py::locked_sequence_expected_keys` 明确说明了这一点，`utils/sequence_dataset.py::GAP_POLICY_ID` 则为这条规则赋予了名称和版本。要求推进距离等于 `step`，就等于断言一个模型族可预测的位置覆盖整个面板网格。对横截面模型族，这一定义本身就能保证；对序列模型族，它按构造就不成立。
#
# 这一断言原本想验证的事情，上一单元格已经依据更恰当的标准验证过了。这里的 `complete` 有严格含义：只有实际写入预测时所用键的摘要与该成员自身配置声明的合格键摘要相同，且评分没有重复、缺失、多余、空值或非有限值，`registry/completeness.py` 才会将该成员标记为完整。因此，如果模型实际预测的步幅大于数据所允许的步幅，报错的会是上一单元格，而非本单元格，错误信息还会列出遗漏的键，而不只是结算时点的数量。在这里用较弱的条件重复检查，只会在这个较弱的条件本身有误时才触发报警。
#
# 不过，仍不能只读一个预测集，就让它代表整个标签。`prediction_coverage.actual_key_digest` 记录每个成员写入预测时使用的键：摘要相同的成员在相同的键上做了预测，每个不同的摘要则对应一个需要单独检查的网格。本案例中，每个标签都有多个这样的网格：在同样的决策时点上，序列模型写出的面板比横截面模型更稀疏。因此，下表分别报告各网格对面板的覆盖情况，`panel_settlements_skipped` 将这种稀疏程度明确显示出来。


# %%
def decision_grids(label: str) -> pl.DataFrame:
    # 中文说明
    # 列出对某个标签做预测时使用的不同键集，并为每个键集给出一个代表成员。
    """The distinct key sets one label was predicted at, with a representative member of each."""
    members = catalog.filter(pl.col("label") == label)
    if members.get_column("decision_key_digest").null_count():
        blank = members.filter(pl.col("decision_key_digest").is_null())
        raise RuntimeError(
            f"{label}: {blank.height} of {members.height} prediction sets record no decision-key "
            f"digest, so the keys they were written at are unknown and cannot be checked; "
            f"first {blank.item(0, 'prediction_hash')}"
        )
    return (
        members.group_by("decision_key_digest")
        .agg(
            prediction_sets=pl.len(),
            families=pl.col("family").unique().sort(),
            reference=pl.col("prediction_hash").min(),
        )
        .sort("prediction_sets", "decision_key_digest", descending=[True, False])
    )


# %%
def declared_gap_policy(reference: str) -> str | None:
    # 中文说明
    # 返回拟合网格成员时采用的缺口处理策略；如果成员未声明策略，则返回 None。
    #
    # 序列模型族会将 `computation.preprocessing.gap_policy` 写入训练规格。这条规则有名称和版本，规定了模型可以读取哪些窗口。横截面模型族则完全不写预处理配置块。直接读取声明，无须判断模型族名称，即使将来加入第五个模型族，这一做法也仍然适用。策略值保存在登记该次拟合所用的规格中，因此始终与它描述的那次运行一致。
    """The gap policy a grid's members were fitted under, or None if they declare none.

    A sequence family writes `computation.preprocessing.gap_policy` into its training spec, a
    named and versioned rule saying which windows it was allowed to read; the cross-sectional
    families write no preprocessing block at all. Reading the declaration rather than testing the
    family name is what keeps this correct when a fifth family arrives, and the value is carried
    in the spec the fit was registered under, so it cannot drift from the run it describes.
    """
    spec = Result.open(study, reference, include_preview=not CANONICAL_RUN).spec()
    training_hash = spec.get("training_hash")
    if not training_hash:
        return None
    training = Result.open(study, training_hash, include_preview=not CANONICAL_RUN).spec()
    return ((training.get("computation") or {}).get("preprocessing") or {}).get("gap_policy")


def decision_timeline(prediction_hash: str) -> pl.DataFrame:
    # 中文说明
    # 返回写入某个预测集时使用的不重复的折与决策时间戳组合。
    """Return the distinct fold and decision timestamps one prediction set was written at."""
    return (
        Result.open(study, prediction_hash, include_preview=not CANONICAL_RUN)
        .load()
        .select("fold", "timestamp")
        .unique()
        .sort("fold", "timestamp")
    )


# %%
def decision_clock() -> pl.DataFrame:
    # 中文说明
    # 给特征面板中的每个结算时点编号，作为读取决策时间的时钟。
    #
    # 采用面板而非标签文件，是因为模型只能在有特征可用时做决策。这里两者相差一段 57 天的溢价指数数据中断期。标签文件没有这个缺口，因为远期收益率只需用价格计算。
    """Every settlement the feature panel holds, numbered. The clock decisions are read on.

    The panel rather than the label file: a model decides where it has features, and the two
    differ here by the 57-day premium-index outage, which the label file does not have because a
    forward return is computed from prices alone.
    """
    panel = (
        pl.read_parquet(
            get_case_study_dir("crypto_perps_funding") / "features" / "financial.parquet"
        )
        .select("timestamp")
        .unique()
        .sort("timestamp")
    )
    return panel.with_row_index("slot")


CLOCK = decision_clock()
CLOCK_DTYPE = CLOCK.schema["timestamp"]


def on_clock_dtype(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 统一时间戳的数据类型，以免按时间戳连接时一行也匹配不到却没有提示。
    #
    # 本案例的 778 份预测产物中，有 200 份使用微秒时间戳，恰好是全部 `deep_learning` 预测集；其余 578 份使用毫秒时间戳，两者都采用 UTC。序列模型的处理流程将数据框送入 pandas 再转回，pandas 的 datetime64[ns] 转回后采用 `us`，而面板写入时采用 `ms`。两者表示的时刻完全相同。
    #
    # **这一差异是有意保留的，不应在源头统一。**
    # `artifact_digest.value_digest` 对时间单位敏感，对时区不敏感。同样两个时刻，以 `ms` 表示时得到的摘要为 `1cc433614b1d12f9`，以 `us` 表示时则为 `963d16e17fb4eb7f`；是否标有 UTC 不影响各自的结果。`computation.expected_prediction_keys.digest` 是根据这一列计算的，因此改写存储单位会改变每次已登记序列模型运行的 `training_hash`，而 `_MIGRATABLE_FIELDS` 只涵盖 `computation.source_identity`。为了消除表示形式的差异而给注册表重新生成键，是这里代价最高的错误。
    #
    # 因此，应在每个执行连接的位置统一时间戳，这里正是这样做的。对于不带时区的值，还会按其实际含义标记为 UTC，而不是删除所有值的时区。先设置时区，再转换类型，因为直接将无时区列转换为带时区的数据类型，会执行时间转换，而不只是附加标记。目前没有任何产物的时间戳缺少时区：`_timestamps_as_utc` 已于 2026-08-28 解决了时区问题，同时有意保留了单位差异。这个分支仍然保留，因为最初正是在与 pandas 来回转换时丢失了时区。
    """One timestamp dtype, so a join on it cannot silently match nothing.

    200 of this case study's 778 prediction artifacts - every `deep_learning` set - carry a
    microsecond timestamp where the other 578 carry milliseconds, both UTC. The sequence path
    round-trips the frame through pandas, whose datetime64[ns] comes back as `us` rather than
    the `ms` the panel is written at. The instants are identical.

    **The divergence is deliberate and must not be unified at the source.**
    `artifact_digest.value_digest` is sensitive to the time unit and insensitive to the zone -
    the same two instants digest to `1cc433614b1d12f9` at `ms` and `963d16e17fb4eb7f` at `us`,
    and identically whether or not they carry UTC. `computation.expected_prediction_keys.digest`
    is taken over this column, so rewriting the stored unit would move `training_hash` for every
    registered sequence run, and `_MIGRATABLE_FIELDS` covers only `computation.source_identity`.
    Reconciling a cosmetic difference by re-keying a registry is the most expensive mistake
    available here.

    So the normalization belongs at each join site, which is what this is. It also stamps a naive
    value as the UTC it is rather than dropping the zone from everything, and the replace comes
    before the cast because casting a naive column to a zoned dtype converts it instead of
    stamping it. No artifact is naive today - `_timestamps_as_utc` closed the zone half on
    2026-08-28, deliberately leaving the unit half alone - and the branch stays because the
    pandas round-trip is what produced the zone loss in the first place.
    """
    dtype = frame.schema["timestamp"]
    if dtype == CLOCK_DTYPE:
        return frame
    stamp = pl.col("timestamp")
    if getattr(dtype, "time_zone", None) is None:
        stamp = stamp.dt.replace_time_zone("UTC")
    return frame.with_columns(stamp.cast(CLOCK_DTYPE))


# %%
def holding_slots(timeline: pl.DataFrame, step: int) -> list[int]:
    # 中文说明
    # 在同一折内，返回序列位置相差 `step` 的决策在面板时钟上的各种不同间隔。
    """The distinct clock distances between decisions `step` positions apart inside a fold."""
    located = on_clock_dtype(timeline).join(CLOCK, on="timestamp", how="left")
    if located.get_column("slot").null_count():
        stray = located.filter(pl.col("slot").is_null()).get_column("timestamp")
        raise RuntimeError(
            f"{stray.len()} decisions sit at timestamps the feature panel does not hold, "
            f"first {stray.min()}"
        )
    return (
        located.sort("fold", "slot")
        .with_columns(pl.col("slot").shift(-step).over("fold").alias("exit"))
        .drop_nulls("exit")
        .select((pl.col("exit") - pl.col("slot")).alias("advanced"))
        .get_column("advanced")
        .unique()
        .sort()
        .to_list()
    )


def skipped_settlements(timeline: pl.DataFrame) -> int:
    # 中文说明
    # 统计每折自身跨度内面板包含、但该网格没有做决策的结算时点数。
    #
    # `holding_slots` 返回去重后的推进距离，可据此判断是否有缺口，却看不出缺口总共占了面板中的多少个时点。这里将这些时点加总，让读者可以直接从表中读出网格的稀疏程度，无须根据推进距离列表推断。
    #
    # 计算时，用每折跨度所含的时点数减去决策数，有意不使用推进距离。如果对各个相继的决策对累加 `advance - step`，一个缺失的结算时点就会被计入 `step` 次。因此，若 `fwd_ret_24h` 网格的 `step` 为 3，报告的缺口大小将是实际的三倍。这里的计算完全不需要步长，因为要数的是面板中有多少个结算时点没有决策，与再平衡频率无关。
    #
    # 这里只统计每折首末决策之间的缺口。某折决策开始得晚或结束得早，是另一个问题，由下方的覆盖报告指出：对照声明的窗口，这些缺失会显示为 `missing_sessions`。只按网格自身首次和末次决策度量跨度，看不到这两端的缺失。
    """Settlements inside a fold's own span that the panel holds and this grid does not decide at.

    `holding_slots` returns the distinct advances, which says whether a gap exists and not how
    much of the panel it costs. This totals it, so a grid's sparsity is a number in the table
    rather than something a reader has to infer from a list of advances.

    Counted as span minus decisions per fold, and deliberately not from the advances: summing
    `advance - step` over consecutive pairs counts one missing settlement `step` times, so an
    `fwd_ret_24h` grid at `step` 3 would report three times the hole it has. This takes no step
    at all, because the question is how many panel settlements are absent, which the rebalance
    cadence does not enter.

    Interior to each fold. A fold's decisions beginning late or ending early is a different
    claim, and the coverage report below is what makes it: those appear there as
    `missing_sessions` against the declared window, which a span measured from the grid's own
    first and last decision cannot see.
    """
    located = on_clock_dtype(timeline).join(CLOCK, on="timestamp", how="left")
    per_fold = located.group_by("fold").agg(
        (pl.col("slot").max() - pl.col("slot").min() + 1 - pl.len()).alias("skipped")
    )
    return int(per_fold.get_column("skipped").sum())


def holding_periods(timeline: pl.DataFrame, step: int) -> list[timedelta]:
    # 中文说明
    # 返回相隔 `step` 个位置的决策之间各种不同的日历时间间隔，供下表使用。
    """The distinct calendar gaps between decisions `step` slots apart, for the table below."""
    return (
        timeline.with_columns(pl.col("timestamp").shift(-step).over("fold").alias("exit"))
        .drop_nulls("exit")
        .select((pl.col("exit") - pl.col("timestamp")).alias("held"))
        .get_column("held")
        .unique()
        .sort()
        .to_list()
    )


def _utc(moment):
    # 中文说明
    # 下方汇总统一使用同一时区，无论源产物带有什么时区信息。
    #
    # 上面的 `on_clock_dtype` 给出了各类产物的数量及时间单位不同的原因。这里做相同的标准化，只是处理对象从连接操作读取的一列变成了表中输出的一个标量。不带时区的值按其实际含义解读为 UTC；若一律删去时区，只会掩盖差异，无法消除差异。
    """One zone for the summary below, whatever the artifact it came from carried.

    The counts and the reason the units differ are on `on_clock_dtype` above; this is the same
    normalization for a scalar the table prints rather than a column a join reads. A naive value
    is read as the UTC it is rather than the zone being dropped from everything, which would
    hide the difference instead of resolving it.
    """
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


# %% tags=["results"]
decision = setup["decision"]
intervals = []
for label in labels:
    step = get_rebalance_step("crypto_perps_funding", label)
    horizon = study.labels.get(label).definition.horizon.upper()
    if not horizon.endswith("H") or not horizon.removesuffix("H").isdigit():
        raise RuntimeError(f"unsupported crypto label horizon {horizon!r}")
    for grid in decision_grids(label).iter_rows(named=True):
        timeline = decision_timeline(grid["reference"])
        advanced = holding_slots(timeline, step)
        intervals.append(
            {
                "label": label,
                "grid": grid["decision_key_digest"][:12],
                "families": "/".join(grid["families"]),
                "prediction_sets": grid["prediction_sets"],
                "information_cutoff": decision["snapshot"],
                "fill": decision["execution_delay"],
                "outcome_horizon": horizon,
                "rebalance_step_slots": step,
                # 刚才通过时钟检查的日历时间间隔。在面板连续的区段内，间隔只有一个值；跨过面板缺口时，还会出现第二个更大的值。这样可以直接从数值看出两种计时方式的差别。
                "calendar_gaps": [str(gap) for gap in holding_periods(timeline, step)],
                "decision_times": timeline.height,
                # 面板包含、但该网格没有做决策的结算时点数。对横截面模型族，这个数为零。对序列模型族，只要有回看窗口因数据不足而无法填满，这个数就不为零。这反映的是面板的特性，而非模型的特性。在这里输出这个数，是为了让读者在跨模型族比较夏普比率时能将其纳入考虑。
                "panel_settlements_skipped": skipped_settlements(timeline),
                "first_decision": _utc(timeline.get_column("timestamp").min()),
                "last_decision": _utc(timeline.get_column("timestamp").max()),
            }
        )
pl.DataFrame(intervals).sort("label", "grid")

# %% [markdown]
# <a id="every-decision-the-declaration-asks-for"></a>
#
# ### 核对声明要求的每一次决策
#
# 上面的间隔检查只看相邻决策之间的距离，看不到缺失的决策。即使某一折提前结束，甚至整折缺失，现有决策之间的间隔仍可能完全正确，因此，一个预测集即使只覆盖其声称时段的一半，也能通过检查。流程中的其他检查同样依赖相对比较：完整性检查把一个配置的键数与同类配置的键数相比，而拟合之前的环节一旦出错，所有同类配置都会一起受到影响。
#
# `check_prediction_coverage` 则对照声明进行检查，依据是 `config/setup.yaml` 中各折的边界以及边界内的各个结算时点。它要求实际出现的折与声明的折完全一致，每个声明的结算时点都有对应的数据行，而且声明的各折合起来覆盖整个窗口。
#
# 哪些结算时点应当纳入声明？刚才的时钟检查回答的就是这个问题，这里的答案也相同。默认情况下，覆盖检查从标签文件读取这些时点。溢价指数数据源中断时，前瞻收益率仍然可以计算，但依赖这一数据源的特征都无法计算。因此，标签文件声明了 2,189 个验证期结算时点，而特征面板中的时点更少。将面板作为决策时间轴传入，可以避免模型因在缺乏输入数据时未作预测而被误判为不完整。这样只会缩小检查范围：面板中存在而标签文件中没有的时间戳，仍不算作结算时点。
#
# **对于每次读取一行数据的模型，面板给出的时间轴恰好合适；对于每次读取六十行的模型，这条时间轴仍然过宽。** 序列模型还会因另一个原因缺少输入，而面板本身无法反映这一点：数据出现缺口后，模型没有完整的回看窗口可读，因此也无法在那些时点作出决策，正如上一段所述。按同样的逻辑，应当进一步收窄时间轴，但这里做不到。序列模型的拟合规格仅在 `expected_prediction_keys` 中以摘要和行数概括了模型可作出决策的键清单，并未保存可供本笔记本作为时间轴传入的各个键。
#
# 因此，每个网格都执行覆盖检查，再根据报告决定是否抛出异常。如果一个网格的成员均未声明 `gap_policy`，它们每次只读取一行数据，面板就恰好是其决策时间轴，覆盖不足即属错误，会触发异常。如果成员声明了缺口策略，上面的 `complete` 检查已经按正确的时间轴核对过：它将实际键集的摘要与配置自身声明的合格键集的摘要进行比对，而非与整个面板比对。因此，这里会把覆盖缺口与产生该缺口的策略一并列出。唯一区别在于报告缺口还是抛出异常；检查没有跳过任何内容，每个网格都经过了度量。
#
# **针对同一批十六个结算时点的两处异常都已移除，此时序列网格有哪些保证，又有哪些方面没有保证？** 仍受检查的有三项：`holding_slots` 会拒绝出现在面板之外的决策时间戳；上面的覆盖检查仍会核对每个网格的分折和窗口覆盖情况；`complete` 则核对实际写入的键与声明的键是否一致。没有保证的是，声明的键本身是否正确。`GAP_POLICY_ID` 是注册时写入规格的模块常量，而 `locked_sequence_expected_keys` 与写入预测的代码路径针对同一数据集运行相同的代码，因此只要两条路径没有分歧，结果就会一致。这意味着 `complete` 确实能用一条代码路径核对另一条，却无法检验规则本身。它自己的文档字符串指出了这个遗留问题：“按规则的第二个版本构建的留出集可以完成注册、通过验证，却在没有任何检查覆盖的地方出错。”这里移除的两处异常也都无法发现这种错误，其中一处甚至根本不可能触发。能发现它的是 `tests/test_sequence_dataset.py`，其中用具体案例检验规则，而不是用规则检验自身。

# %% tags=["results"]
coverage = [
    (
        grid,
        declared_gap_policy(grid["reference"]),
        check_prediction_coverage(
            Result.open(study, grid["reference"], include_preview=not CANONICAL_RUN).load(),
            "crypto_perps_funding",
            label,
            case_dir=study.root,
            decision_axis=CLOCK.get_column("timestamp"),
            folds=PREVIEW_FOLDS or None,
            # 在下方读取报告，此处先不抛出异常：相对于面板时间轴的覆盖缺口是否属于错误，取决于网格成员自身的声明。
            raise_on_gap=False,
        ),
    )
    for label in labels
    for grid in decision_grids(label).iter_rows(named=True)
]
# 声明的缺口策略只能解释一种缺口。`missing_sessions` 表示某个模型族实际作出预测的时点少于面板中已有的声明结算时点，这是回看窗口要求造成的。`missing_fold`、`undeclared_fold`、`out_of_window` 和 `unaccounted_window` 则表示分折或窗口覆盖有误，任何缺口策略都不允许这类错误，上面的完整性检查也无法发现它们：只要预期键和实际键采用了同样错误的分折，检查就会通过。
EXPLAINED_BY_A_GAP_POLICY = frozenset({"missing_sessions"})
for _grid, _gap_policy, _report in coverage:
    if _gap_policy is None:
        _report.raise_if_incomplete()
        continue
    unexplained = [gap for gap in _report.gaps if gap.kind not in EXPLAINED_BY_A_GAP_POLICY]
    if unexplained:
        raise CoverageError(
            f"{_report.case_study}/{_report.label}/{_report.split} grid "
            f"{_grid['decision_key_digest'][:12]} declares gap_policy {_gap_policy!r}, which "
            f"explains a session a lookback cannot reach and nothing else; "
            + "; ".join(str(gap) for gap in unexplained)
        )
pl.DataFrame(
    [
        {
            "label": report.label,
            "grid": grid["decision_key_digest"][:12],
            "families": "/".join(grid["families"]),
            "declared_folds": report.declared_folds,
            "declared_sessions": report.expected_sessions,
            "observed_sessions": report.observed_sessions,
            "gap_policy": gap_policy or "",
        }
        for grid, gap_policy, report in coverage
    ]
).sort("label", "grid")

# %% [markdown]
# <a id="3-which-entry-rules-the-universe-can-support"></a>
#
# ## 3. 合约池支持哪些入场规则
#
# `config/setup.yaml` 为这一阶段声明了两个维度。**top-k** 规则做多得分最高的 k 个合约，做空得分最低的 k 个合约。**分位数**规则将横截面分成人数相同的组，对两端的组分别做多和做空；如果分为五组，就是做多得分最高的五分之一，做空得分最低的五分之一。
#
# 两种规则都构建多空组合，而同一合约不能同时出现在组合的多头和空头两侧，因此，top-k 规则要求每个交易时点都有 `2k` 个不同的合约提供报价。这里的合约池包含十九个永续合约，构成一个非平衡面板：合约上市时才进入面板，因此早期时点的合约不足十九个。声明的网格要求 k 分别取 3、5 和 10。多空各十个合约需要二十个不同的标的，而合约再齐全也只有十九个，因此这个网格成员并非表现不佳的策略，而是横截面无法满足的要求。
#
# `get_entry_schemes_for` 按上述条件计算并返回可行的网格成员。值得明确查看它剔除了哪些成员：一条规则如果悄无声息地从遍历结果中消失，看上去就和从未声明过一样。
#
# **规则可行，并不意味着每次决策都能按要求建足仓位。** 筛选器依据合约池声明的十九个合约，判断一条规则是否有可能建足仓位。至于某个具体时点能否建足，则要视当时的情况而定：分配器在每个时点计算 `min(k, n/2)`，因此，即使规则通过了筛选，只要横截面的合约数量不足，实际选取的标的就仍会少于规则要求的数量。下图展示了这两个问题的区别，而可行性表和回测都没有报告这一点。

# %%
n_assets = int(setup["universe"]["n_assets"])
declared = setup["backtest"]["sweep"]
schemes_by_label = {}
for label in labels:
    schemes = get_entry_schemes_for(
        "crypto_perps_funding", label, n_assets=n_assets, long_short=True
    )
    if not schemes:
        raise RuntimeError(f"no feasible entry rule remains for {label}")
    schemes_by_label[label] = schemes

feasibility = pl.DataFrame(
    [
        {
            "label": label,
            "axis": "top_k",
            "requested": f"k={k}",
            "contracts_needed": 2 * int(k),
            "runs": any(scheme.get("top_k") == int(k) for scheme in schemes_by_label[label]),
        }
        for label in labels
        for k in declared["top_k_grid"][label]
    ]
    + [
        {
            "label": label,
            "axis": "quantile",
            "requested": f"{q} groups",
            "contracts_needed": 2 * int(q),
            "runs": any(scheme.get("n_quantiles") == int(q) for scheme in schemes_by_label[label]),
        }
        for label in labels
        for q in declared["quantile_grid"][label]
    ]
).sort("label", "axis", "requested")
feasibility

# %% [markdown]
# <a id="how-thin-the-panel-actually-gets"></a>
#
# ### 面板中的合约最少有多少
#
# 上面的数量对应所有合约均已上市时的合约池。某一天能否按规则建足仓位，取决于有多少个合约在*当时*提供报价。这个数量是一个时间序列，并非常数。图中将该序列与声明的网格所要求的两个门槛作了对照。
#
# 图中统计的是该标签覆盖最广的决策网格上有评分的合约数，也就是最多预测集共用的那个网格。如果选用更稀疏的网格，画出的面板就会比市场实际提供的合约范围更窄，反映的是模型自身的覆盖范围，而非当时可交易的范围。

# %%
widest_grid = decision_grids(labels[0]).row(0, named=True)
breadth = (
    Result.open(study, widest_grid["reference"], include_preview=not CANONICAL_RUN)
    .load()
    .group_by("timestamp")
    .len()
    .sort("timestamp")
)

# %%
fig_breadth = go.Figure(
    go.Scatter(
        x=breadth.get_column("timestamp").to_list(),
        y=breadth.get_column("len").to_list(),
        mode="lines",
        line={"color": COLORS["blue"], "width": 1.5},
        name="Contracts scored",
    )
)
for k, style in ((5, "dot"), (10, "dash")):
    fig_breadth.add_hline(
        y=2 * k,
        line={"color": COLORS["amber"] if k == 10 else COLORS["neutral"], "dash": style},
        annotation_text=f"needed for k={k} a side",
        annotation_position="top left",
    )
# 显示文字：决策时间戳
# 显示文字：获评合约数
fig_breadth.update_layout(
    title={
        "text": "The panel never supports a ten-a-side long-short book"
        "<br><sup>Contracts scored at each eight-hour decision, validation period</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Decision timestamp",
    yaxis_title="Contracts scored",
    showlegend=False,
)
# 显示文字：折线图显示验证期内每八小时一次决策时获评的永续合约数。两条水平参考线分别位于十个和二十个合约处，标示多空各五个和各十个合约的组合所需的合约数。该序列在 2022 年 1 月从十四个合约起步，期末达到十九个，始终没有触及二十个合约的参考线，因此多空各十个的规则从未能建足仓位。合约数曾在两个独立时段跌破十个，并非持续下行：2022 年 10 月 2 日至 11 月 2 日降至五个，2023 年 4 月 9 日至 5 月 10 日降至八个。两个时段各含九十三次决策，合计占 2,189 次决策中的 186 次。在这些时点，多空各五个的规则会根据横截面可提供的合约数缩减持仓数量，仍可运行。
show_plotly_with_alt(
    fig_breadth,
    "Line chart of the number of perpetual contracts scored at each eight-hour decision over the "
    "validation period, with two horizontal reference lines at ten and twenty contracts marking "
    "what a five-a-side and a ten-a-side long-short book need. The series starts at fourteen "
    "contracts in January 2022 and ends at nineteen, and it never touches the twenty line, so "
    "the ten-a-side rule is never fillable. It drops below the ten line in two separate "
    "episodes rather than trending: to five between 2 October and 2 November 2022, and to eight "
    "between 9 April and 10 May 2023, ninety-three decisions each and 186 of 2,189 in total. "
    "Across those the five-a-side rule truncates to whatever the cross-section holds rather "
    "than failing.",
)

# %% [markdown]
# <a id="4-running-the-grid"></a>
#
# ## 4. 运行网格回测
#
# `run_backtests` 接收选中的目录行和一条入场规则，将每一行与该规则解析为完整的策略规格，依据规格计算标识，然后才执行回测。解析时会纳入本案例的具体设置：`config/backtest/base.yaml` 中的引擎配置、费率表、成交时点和价格序列。本案例还单独纳入官方资金费率，逐一匹配价格数据所覆盖的合约代码与时间戳组合。所有这些内容都参与计算结果标识的哈希值，因此，如果某次运行的资金费率数据发生了变化，它就会产生一项新结果，而非同一结果换了一组数字。
#
# 每个标签的价格数据只加载一次，然后传入回测接口。若由接口自行加载，读到的行完全相同，但每个配置都要加载两次。
#
# 每次调用都会发布一个不可变的总体，成员恰好是即将执行的各项回测，并要求执行后每个成员都已存在且完整。重新运行笔记本时，会推导出相同的标识，发现这些标识已注册，便直接返回已存储的结果，无需重新执行。因此，第二次运行的成本只是读取数据。

# %%
config = get_backtest_config("crypto_perps_funding")
# 显示文字：成本：每条交易腿的佣金为 `{config.commission_bps:.1f}` 个基点，滑点为 `{config.slippage_bps:.1f}` 个基点，投入资本为 `{config.initial_cash:,.0f}`
print(
    f"Costs: {config.commission_bps:.1f} bps commission and "
    f"{config.slippage_bps:.1f} bps slippage per leg, on {config.initial_cash:,.0f} of capital"
)

# %%
executions = []
for label in labels:
    prices = load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=0
    )
    label_rows = catalog.filter(pl.col("label") == label)
    for scheme in schemes_by_label[label]:
        signal = {key: value for key, value in scheme.items() if key != "name"}
        signal_population = f"crypto-signal-{label}-{scheme['name']}-{POPULATION_SUFFIX}"
        execution = run_backtests(
            study,
            predictions=label_rows,
            signal=signal,
            prices=prices,
            chapter="ch16",
            # 总体按定义属于正式运行，无论当前采用哪个执行层级，具名总体都会写入共享注册表。因此预览运行不指定总体名称，下游阶段直接读取其执行结果。
            population_name=signal_population if CANONICAL_RUN else None,
            # 声明给出的是名称而非哈希值，因此必须先依据注册表解析名称，再传给 `create`。`create` 会将传入的值与当前生效代的哈希值比较，两者不符就会拒绝，而字符串 "live" 并非哈希值。`population_supersedes` 将它解析为最新一代的哈希值；如果传入该值会遭到拒绝，例如使用全新克隆的仓库、执行预览运行，或该名称尚无已发布的代，它就不传这个值，这样读者仍能发布第一代。
            supersedes=(
                population_supersedes(
                    study,
                    name=signal_population,
                    declared=SUPERSEDES_BACKTESTS.get(signal_population),
                )
                if CANONICAL_RUN
                else None
            ),
        )
        executions.append((label, scheme["name"], execution))
        # 显示文字：`{label}` / `{scheme['name']}`：已注册 `{len(execution.results)}` 项回测
        #   本次执行：`{execution.disclosure()}`
        print(
            f"{label} / {scheme['name']}: {len(execution.results)} backtests registered\n"
            f"  this execution: {execution.disclosure()}"
        )

# %% [markdown]
# <a id="the-candidate-set-each-label-hands-on"></a>
#
# ### 每个标签传给下游的候选集
#
# **候选集**是下游阶段可以从中选择的总体。结果一经写入，就已存在于注册表中；要取得参与比较的资格，还须由候选集单独将其纳入。每个标签对应一个候选集，包含该标签在两种入场规则下的所有基线。[`14_portfolio_management`](14_portfolio_management.ipynb) 按名称打开候选集，无需接收一份哈希值列表。
#
# 候选集也属于正式运行，`CandidateSet.create` 会拒绝预览成员。因此，预览运行不会改动筛选流程中各个具名候选池，下游阶段会直接读取该次运行的回测目录。

# %%
signal_candidate_members: dict[str, list[str]] = {}
for label in labels:
    members = [
        result
        for member_label, _, execution in executions
        if member_label == label
        for result in execution.results
    ]
    candidate_set_name = f"crypto-signal-{label}"
    if CANONICAL_RUN:
        candidates = CandidateSet.create(
            study,
            candidate_set_name,
            members,
            supersedes=candidate_set_supersedes(
                study,
                name=candidate_set_name,
                declared=SUPERSEDES_CANDIDATES.get(candidate_set_name),
            ),
        )
        signal_candidate_members[label] = list(candidates.members)
        print(f"{candidates.name}: {len(candidates.members)} members")
    else:
        signal_candidate_members[label] = [result.hash for result in members]
        # 显示文字：`{candidate_set_name}`（预览）：`{len(members)}` 个成员，未冻结
        print(f"{candidate_set_name} (preview): {len(members)} members, not frozen")

# %% [markdown]
# <a id="5-what-came-out"></a>
#
# ## 5. 回测结果
#
# 每个标签与入场规则的组合占一行，数据从注册表读回，而非取自循环返回的对象。`sharpe` 是平均日收益率与日收益率标准差之比，按加密资产全年 365 天的交易日历年化。各配置的中位数和分布范围描述了整个总体，高于零的配置数则表明其中有多少配置实现了盈利。`avg_turnover` 表示平均每次再平衡时换手的持仓占组合的比例，佣金和滑点两列都按这部分换手计费。
#
# 这里按哈希值读取本次运行刚注册的记录，并未读取注册表中的所有信号阶段记录。注册表保留了历次运行的每一代结果，如果扩大读取范围，就会同时列出已停用代和当前代的回测：此前每条规则实际执行了 262 项 `fwd_ret_8h` 回测，渲染后的笔记本却显示有 346 项，下方所有的中位数和分布范围也都按两代结果的并集计算。

# %% tags=["results"]
swept = [result.hash for _, _, execution in executions for result in execution.results]
results = study.backtests.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("backtest_hash").is_in(swept)
)
if results.height != len(swept):
    raise RuntimeError(
        f"{len(swept)} backtests were executed and {results.height} read back from the registry"
    )
if results.filter(~pl.col("complete")).height:
    raise RuntimeError("the signal-stage backtest catalog contains incomplete members")

signal_grid = (
    results.with_columns(
        entry_rule=pl.when(pl.col("signal_method") == "equal_weight_top_k")
        .then(
            pl.lit("top-")
            + pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k")
            + pl.lit(" a side")
        )
        .otherwise(pl.col("signal_method"))
    )
    .group_by("label", "entry_rule")
    .agg(
        backtests=pl.len(),
        median_sharpe=pl.col("sharpe").median(),
        min_sharpe=pl.col("sharpe").min(),
        max_sharpe=pl.col("sharpe").max(),
        above_zero=(pl.col("sharpe") > 0).sum(),
        median_turnover=pl.col("avg_turnover").median(),
        median_trades=pl.col("num_trades").median(),
    )
    .sort("label", "entry_rule")
)
signal_grid

# %% [markdown]
# **`entry_rule` 表示所要求的入场规则，并不代表每次决策的实际交易情况。** 行标签取自已注册规格中的 `strategy.signal.top_k`，因此，`top-5 a side` 这一行是按它要求构建的组合命名的。分配器在每次决策时取 `min(k, n/2)`，所以名称所示的合约数有多常超过实际持仓数，既取决于面板，也取决于 `k`：
#
# - **`top-5 a side` 在 186 次决策中缩减了持仓合约数**，涵盖合约不足十个的两个时段。多空各五个需要十个不同的合约，而面板在第一个时段只有五个，在第二个时段也只有八个。
# - **`top-3 a side` 在 93 次决策中缩减了持仓合约数**，仅发生在只有五个合约的时段。面板有八个合约时，`min(3, 4)` 等于 3，多空各三个的组合恰好可以按要求建足仓位。
# - 分位数规则按当时报价合约数的一定比例选取合约，没有必须达到的固定数量，因此不受影响。
#
# 四个标签下，缩减持仓合约数的决策次数相同：它们都在同一套八小时决策网格上作出预测，`fwd_ret_24h` 的区别仅在于开仓后的持有时间，开仓时点并无不同。`fwd_ret_24h` 有 2,187 次决策，其他标签有 2,189 次，这是因为前者的预测期限较长，每一折末尾的两个时点都被排除了。
#
# 这是读表时需要注意的地方，并非结果存在缺陷。对于同一标签，各配置在相同日期面对相同的横截面，所以，即使名称高估了实际持仓合约数，各行之间的比较仍然成立。

# %% [markdown]
# <a id="the-spread-the-baseline-produces"></a>
#
# ### 基线结果的分布范围
#
# 每个标签对应一个子图，图中每条入场规则对应一个分布，涵盖该标签声明的全部配置。零线是参照线：落在零线以下的点表示，按该配置的排名等权交易，扣除声明的交易成本和实际支付的资金费用后，在验证期内发生了亏损。
#
# 重点看分布的*宽度*，而非极值。同一子图中的每个配置都在相同的时间戳面对相同的合约，因此，子图内的分布范围反映了固定仓位分配方式时，更换模型所产生的差异。后续阶段带来的改进必须超过这一幅度，才值得引入额外的复杂性。子图中的最高点是多次抽取结果中的最大值，其中有多少来自抽样偶然性，而非模型本身，正是 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 要考虑的问题。

# %%
panel_labels = [label for label in labels if results.filter(pl.col("label") == label).height]
fig_spread = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=panel_labels,
)
rules = sorted(set(results.get_column("signal_method")))
for row, label in enumerate(panel_labels, start=1):
    for rule, color in zip(rules, (COLORS["blue"], COLORS["amber"]), strict=False):
        panel = results.filter((pl.col("label") == label) & (pl.col("signal_method") == rule))
        fig_spread.add_trace(
            go.Box(
                x=panel.get_column("sharpe").to_list(),
                name=rule,
                marker_color=color,
                boxpoints="all",
                jitter=0.4,
                pointpos=0,
                marker={"size": 3, "opacity": 0.5},
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
    fig_spread.add_vline(
        x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
# 显示文字：验证期年化夏普比率
fig_spread.update_xaxes(title_text="Annualized validation Sharpe", row=len(panel_labels), col=1)
# 显示文字：按标签和入场规则划分的等权基线夏普比率
# 显示文字：入场规则
fig_spread.update_layout(
    title="Equal-weight baseline Sharpe by label and entry rule",
    height=260 * len(panel_labels),
    width=1000,
    legend_title="Entry rule",
    margin=dict(t=90),
)
# 显示文字：箱线图展示验证期年化夏普比率，每个预测标签对应一个子图，子图中每条入场规则对应一个箱体，每个配置都以一个点叠加在图上。每个子图在零值处都有一条竖直虚线。所有子图中的分布都横跨零值；在每个标签下，两条入场规则的分布都高度重叠。因此，两条规则的表现没有明显区别，也没有哪个标签的表现与其余标签明显不同。
show_plotly_with_alt(
    fig_spread,
    "Box plots with every configuration overlaid as a point, one panel per prediction label and "
    "one box per entry rule within each panel, showing annualized validation Sharpe. Each panel "
    "carries a dashed vertical line at zero. The distributions straddle zero in every panel and "
    "the two entry rules overlap heavily within each label, so neither rule separates from the "
    "other and no label separates from the rest.",
)

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 值得注意的几点
#
# **等权基线用于衡量变化，本身并非候选策略。** 有了这条基线，后续阶段就可以每次只改变一个因素，并据此解释结果差异。`14_portfolio_management` 改变仓位大小，[`16_costs`](16_costs.ipynb) 改变成本假设，[`15_risk_management`](15_risk_management.ipynb) 调整额外的离场规则。每次比较都采用相同的排名、时间戳和资金费用。如果更换模型的*同时*改变仓位大小，就无法单独衡量其中任何一个因素。
#
# **资金费用结算纳入了结果标识，这使后续比较成为可能。** 这里没有在事后重建净值曲线来补计资金费用。假如这样做，已注册的收益率和计入资金费用后的收益率就会成为共用一个哈希值的两条不同序列，每个下游阶段都需要另行指明读取哪一条。由于结算在引擎内完成，注册的收益率、换手率和回撤都描述同一个组合。
#
# **横截面无法满足某个网格成员的持仓要求，反映的是声明有问题，并非一项回测结果。** 多空各十个合约的规则列在 `setup.yaml` 中，却从未执行，笔记本正是为此并列报告了所要求的规则数和实际执行的规则数。另一种做法是让引擎按现有合约建仓，仍将其称为多空各十个的组合，这样报告中的名称就与实际结果不符。
#
# **只有两折，横截面不足二十个合约。** 上述每个夏普比率都根据两个验证年度估计，所用面板在期初的合约数还少于期末。因此，即使出于与模型无关的原因，同一子图中的结果也会分布得很宽，与这一范围相当的差异本身说明不了什么。
#
# **已知局限。** 基线对所有合约采用统一的佣金费率和滑点，而交易所公布的费率表将规模最大的合约与其余合约区别对待。`16_costs` 会改变这一假设，以检验其影响。持仓时间严格等于标签的预测期限，没有离场条件；`15_risk_management` 会放宽这一限制。此外，这里的所有数值都在验证折上测得，而本案例进行到这份笔记本时，已经多次使用过这些验证折。
#
# **下一步**：[`14_portfolio_management`](14_portfolio_management.ipynb) 将固定排名和入场规则，改变分配给每个入选头寸的资金量。
