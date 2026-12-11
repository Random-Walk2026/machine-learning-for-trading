from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from case_studies.utils.coverage import CrossSectionReport

# 所有回测遍历均排除的模型族，因为其预测不含 y_score 列。
_BACKTEST_EXCLUDED_FAMILIES: set[str] = {"causal_dml"}

# `cross_sectional_ic_series` 为某日返回相关系数所需的最小横截面样本数。所有案例的调用点都设为 5，而库的默认值为 10。
IC_MIN_OBS = 5


def require_bool_parameter(name: str, value: object) -> bool:
    # 中文说明
    # 返回笔记本开关的值，非布尔值一律拒绝。
    #
    # Papermill 的原始参数形式（`-r`，即 nb-run 的 `NAME=value`）会将每个值按字符串注入，而字符串 "False" 在布尔判断中为真。授权删除已登记结果的开关绝不能把 "False" 解读为同意。
    """Return a notebook switch's value, refusing anything that is not a bool.

    Papermill's raw form (`-r`, nb-run's `NAME=value`) injects every value as a string, and the
    string "False" is truthy. A switch that authorizes deleting registered results must not read
    "False" as yes.
    """
    if not isinstance(value, bool):
        raise TypeError(
            f"{name} must be True or False, got {value!r} ({type(value).__name__}). "
            f"Leave it out to keep the notebook's default, or pass it typed and spelled exactly "
            f"True or False: nb-run {name}:=False, papermill -p {name} False."
        )
    return value


def defined_ic(frame: pl.DataFrame, ic_col: str = "ic") -> pl.DataFrame:
    # 中文说明
    # 从 IC 序列中剔除相关系数未定义的日期。
    #
    # 某日品种数低于 `IC_MIN_OBS`，或所有预测值相同，或所有收益值相同，都无法计算秩相关。ml4t-diagnostic 0.1.2 及以后版本会将这类日期报告为 null；但 polars 区分 null 和 NaN，该版本发布前写出的 `daily_metrics.parquet` 文件保存的却是 NaN。因此仅用 `drop_nulls` 仍会留下 NaN，之后任何均值、标准差或滚动均值只要遇到一个 NaN 就会变为 NaN。
    #
    # 凡从磁盘读回 IC 序列，或准备对其计算统计量，均应使用本函数，替代 `drop_nulls(ic_col)`。
    """Drop the dates of an IC series whose coefficient is undefined.

    A date with fewer than `IC_MIN_OBS` names, or with every prediction or every
    return tied, has no rank correlation. ml4t-diagnostic 0.1.2 and later report
    such a date as null, but polars treats null and NaN as different values and
    `daily_metrics.parquet` files written before that release carry NaN instead.
    A `drop_nulls` alone therefore leaves the NaN in place, and one NaN turns any
    mean, std or rolling mean taken afterwards into NaN.

    Use this wherever an IC series is read back from disk or crosses into a
    statistic, rather than `drop_nulls(ic_col)`.
    """
    if ic_col not in frame.columns:
        return frame
    return frame.filter(pl.col(ic_col).is_not_null() & pl.col(ic_col).is_finite())


# 九个案例的预测 Parquet 文件结构并不统一，因此有效性规则要先识别列名，再计数。实测中，etfs / fx_pairs / us_firm_characteristics 使用 prediction+actual+symbol，sp500_equity_option_analytics 使用 y_score+y_true+symbol，cme_futures 则以 product 为键。
_PREDICTION_ALIASES = ("prediction", "y_score", "y_pred", "score")
# 优先采用 `eval_actual`。对于分类标签，所存 IC 是根据连续收益计算的；`registry/store.py:712-745` 将该收益按此名称写在类别目标旁边。若优先解析 `actual`/`y_true`，就会按类别列判断某日是否有效，与指标实际上使用收益列的做法不符。
_ACTUAL_ALIASES = ("eval_actual", "actual", "y_true", "realized", "target")
_ENTITY_ALIASES = ("symbol", "product", "asset", "entity")


def _first_present(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    return next((a for a in aliases if a in columns), None)


def _is_finite(dtype: pl.DataType, column: str) -> pl.Expr:
    # 中文说明
    # 当列中含有符合 IC 序列要求的实数时返回真。
    #
    # null、NaN 和无穷值均表示该实体不参与当日的秩相关。非浮点列没有定义 ``is_finite``，此时只需判断是否为非空值。
    """True where the column holds a real number, as the IC series requires.

    Null, NaN and infinity each mean the entity contributes nothing to that date's
    rank correlation. ``is_finite`` is undefined on a non-float column, where being
    non-null is the whole of the condition.
    """
    if dtype.is_float():
        return pl.col(column).is_not_null() & pl.col(column).is_finite()
    return pl.col(column).is_not_null()


def excluded_families(case_study: str, *, for_backtest: bool = False) -> set[str]:
    return set(_BACKTEST_EXCLUDED_FAMILIES) if for_backtest else set()


def excluded_family_sql(
    case_study: str, family_column: str = "family", *, for_backtest: bool = False
) -> tuple[str, list[str]]:
    excluded = sorted(excluded_families(case_study, for_backtest=for_backtest))
    if not excluded:
        return "", []

    placeholders = ", ".join("?" for _ in excluded)
    return f" AND {family_column} NOT IN ({placeholders})", excluded


# 预测恒定的折在登记库中有两种表现形式，检验必须兼顾两者。九个登记库中有五个将其 IC 存为 NULL；`nasdaq100_microstructure` 则存为一个原文称为“次正规数”（denormal）的值。该折的预测值在显示精度下相同，按位比较却并非完全一致，因此仍能算出逐日 IC 序列，均值约为 2e-16，而非未定义。〔译注：约 2e-16 的值在常用双精度浮点格式中仍是正规数。此处原文用 denormal 指实测中极接近零的非零 IC。〕
#
# `1e-12` 并非调参得来，而是落在两个观测群体之间无人占据的区间。2026-09-12 对九个登记库的测量显示：24 行的绝对值低于 1e-12，全是 nasdaq 在三个连续标签上的四组 LASSO/ElasticNet 配置，最小为 2.0048e-16。所有案例中最小的合法 |ic| 是 3.1941e-07（`sp500_equity_option_analytics`），接下来是 4.0948e-06、4.4127e-06、5.9011e-06 和 6.5706e-06。两组相差九个数量级，1e-12 到 1e-9 之间的任意阈值都会选出完全相同的行，其他案例均不受影响。
#
# 检验还包括 `ic_std`，因为单靠 `ic` 不能区分一折得到近零均值的两条途径。`fold_metrics.ic` 是 `ic_result["ic_mean"]`（`registry/metrics.py:121`），即本折各横截面 Spearman IC 的均值。因此，如果一折能正常排序、只是各日 IC 正负抵消，平均值也会接近零。这样的一折是真实有效的结果，不能排除。两者要靠离散度区分：互相抵消的序列具有较大的 `ic_std`，恒定序列则没有离散度。
#
# 2026-09-12 测量九个登记库中的 38,518 条逐折记录。原文将 24 行的 `ic` 值称作次正规数（denormal）；这 24 行中，其 `ic_std` 为 1.95e-17 至 2.02e-17；其他行的 `ic_std` 最小为 1.69e-03（`us_equities_panel`），最大为 0.269，足足相隔十四个数量级。所有登记库均未发现 `ic` 非空而 `ic_std` 为空的行，因此联合判断无须另设空值分支。采用这种写法真正重要的原因是，检验条件本身就能排除正负抵消的情况，而不需要以“尚未出现反例”为依据。
_DEGENERATE_IC_EPS = 1e-12
_DEGENERATE_SUBQUERY = (
    "SELECT prediction_hash FROM fold_metrics WHERE ic IS NULL "
    f"OR (abs(ic) < {_DEGENERATE_IC_EPS} AND ic_std < {_DEGENERATE_IC_EPS})"
)


def degenerate_prediction_sql(prediction_hash_column: str = "p.prediction_hash") -> str:
    # 中文说明
    # 用于排除含有任一恒定预测折的预测集的 SQL 条件。
    #
    # 当正则化线性模型（``alpha_frac`` 较高的 LASSO / ElasticNet）在某一折把所有系数都收缩到零时，该折的预测值恒定，其 IC 不携带信息。此时计算汇总的逐日 IC 会纳入一个无法对样本排序的折，导致结果有偏（通常偏高），不能视为有效的模型结果。这类预测集绝不能入选回测或任何后续排行榜。
    #
    # **IC 并不总是 NULL，过去只检查 NULL 才使这一问题一直未被发现。** 如果一折中的所有预测值完全相同，相关系数确实未定义，存储为 NULL；如果预测值在显示精度下相同，按位比较却并非完全一致，就会得到一个有定义的 IC，原文称其为“次正规数”（denormal）。这两种情况属于同一缺陷，SQL 条件会将两者都排除。阈值所依据的测量见 ``_DEGENERATE_IC_EPS``。〔译注：原文所举约 2e-16 的 IC 在常用双精度浮点格式中仍是正规数。这里的阈值依据实测值设定。〕
    #
    # 返回以 ``" AND "`` 开头、可追加到 WHERE 子句的 SQL 片段，无须绑定参数。请传入外层查询中指向 ``prediction_hash`` 的列表达式，默认为 ``p.prediction_hash``。
    """SQL clause excluding prediction sets with any constant-prediction fold.

    When a regularized linear model (LASSO / ElasticNet at high ``alpha_frac``)
    shrinks every coefficient to zero on a fold, that fold's predictions are
    constant and its IC carries no information. The pooled daily IC is then
    computed over a fold that ranks nothing, which biases it (typically upward)
    and is not a valid model result. Such prediction sets must never be selected
    for backtesting or any follow-on leaderboard.

    **The IC is not always NULL, and testing only for NULL is how this stayed
    invisible.** A fold whose every prediction ties does collapse to an undefined
    correlation and is stored as NULL; a fold whose predictions are constant to
    display precision but not bit-identical produces a defined, denormal IC
    instead. Both are the same defect and the clause excludes both - see
    ``_DEGENERATE_IC_EPS`` for the measurement behind the threshold.

    Returns a fragment beginning with ``" AND "`` suitable for appending to a
    WHERE clause; takes no bound parameters. Pass the column expression naming
    ``prediction_hash`` in the surrounding query (default ``p.prediction_hash``).
    """
    return f" AND {prediction_hash_column} NOT IN ({_DEGENERATE_SUBQUERY})"


def degenerate_prediction_hashes(case_dir: Path) -> set[str]:
    # 中文说明
    # 以集合返回 ``degenerate_prediction_sql`` 排除的预测集。
    #
    # 这里与执行筛选使用同一规则和来源，供需要解释哪些项被排除的调用方使用。总体在任何模型拟合之前就已声明，而退化只有拟合后才显现。因此核对声明总体和排行榜时，必须允许排行榜剔除这些行，否则会把合理排除误报为成员缺失。若登记库或相应表不存在，返回空集。
    """The prediction sets ``degenerate_prediction_sql`` excludes, as a set.

    Same rule and same source, for a caller that has to reason about the exclusion rather than
    apply it. A population is declared before anything is fitted and degeneracy is only visible
    afterwards, so a cross-check between a declared population and a leaderboard has to allow
    for the rows the leaderboard drops - otherwise it reports a correct exclusion as a missing
    member. Returns an empty set when the registry or the table is absent.
    """
    import sqlite3

    db_path = Path(case_dir) / "run_log" / "registry.db"
    if not db_path.is_file():
        return set()
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='fold_metrics'"
        ).fetchone():
            return set()
        return {row[0] for row in db.execute(f"SELECT DISTINCT {_DEGENERATE_SUBQUERY[7:]}")}


def incompletely_registered_predictions(case_dir: Path, hashes: Iterable[str]) -> dict[str, str]:
    # 中文说明
    # 找出 ``hashes`` 中已经登记却未完成的项，并说明每项缺少什么。
    #
    # ``prediction_metrics`` 里有一条汇总记录，并不能证明预测集已完整交付。覆盖范围、汇总指标及逐折指标是分次提交的；若中途打断，产生的哈希在每个指标查询中都可见，却会被 `PredictionResult.complete` 拒绝。只读汇总指标的排行榜会仅按已经完成的折给成员评分，而较短的窗口通常也更容易取得成绩。
    #
    # 检查覆盖状态是否为 ``complete``、每个预期折是否各有一条 ``fold_metrics`` 记录，以及磁盘上是否存在预测 Parquet 文件。完全没有覆盖记录的成员不在这里报告，参见 :func:`predictions_without_coverage`，它区分证据缺口和运行中断。只查文件是否存在，不读取内容。`PredictionResult.complete` 会重新计算文件摘要；对于每次执行都要核对上千个成员的调用方，这意味着数分钟 I/O，而且那项检查发现的是登记后发生的数据损坏，此处要找的是登记中断。如果某成员的产物已删除或从未写出，则情况不同：登记库仍列出它，排行榜仍给它排名，`load_predictions` 却会悄无声息地返回空结果。
    #
    # 为未达要求的成员返回 ``{hash: reason}``。若全部已交付，或登记库没有可用于检查的覆盖表，则返回空映射。
    """Which of ``hashes`` are registered but not finished, and what is short in each.

    A headline row in ``prediction_metrics`` is not evidence that a prediction set arrived.
    Coverage, the headline metrics and the per-fold metrics are committed as separate writes,
    so a run interrupted between them leaves a hash that every metrics query returns and that
    `PredictionResult.complete` rejects. A leaderboard reading the headline alone then scores a
    member over the folds it managed, and a short window is an easier window.

    Checks coverage reporting ``complete``, one ``fold_metrics`` row per expected fold, and the
    predictions parquet on disk. A member with no coverage row at all is not reported here -
    see :func:`predictions_without_coverage`, which separates a gap in the evidence from a run
    that stopped part way. The file is checked for existence and not read:
    `PredictionResult.complete` re-digests it, which is minutes of I/O for a caller running this
    over a thousand members on every execution, and the failure that catches is corruption after
    registration rather than the interrupted registration at issue. A member whose artifact was
    deleted or never written is a different matter - the registry still lists it, the leaderboard
    still ranks it, and `load_predictions` then returns nothing for it without saying so.

    Returns ``{hash: reason}`` for the members that fall short, empty when they all arrived or
    when the registry has no coverage table to check them against.
    """
    run_log = Path(case_dir) / "run_log"
    db_path = run_log / "registry.db"
    predictions_dir = run_log / "predictions"
    wanted = sorted(set(hashes))
    if not wanted or not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not {"prediction_coverage", "fold_metrics"} <= tables:
            return {}
        # 要看各项计数，不能只看 `status`。`status` 是已存的判定，而现存记录无法反驳它：覆盖不完整时登记就会报错，生产环境各处的 `allow_partial` 都默认为 False，因此遭拒的评估根本不会写入，九个登记库合计 6,480 行该列全部为 `complete`。仅读取它，只是重复该行存在本身已经表达的信息。各项计数才是产生判定的证据，记录上完全可能出现与判定矛盾的计数。
        #
        # 在当前材料上，这种矛盾并未显现，这次改动也不能解决这个问题。2026-09-18 实测，全部 6,480 行的下述五项信号都正常：`n_missing`、`n_extra`、`n_duplicates` 均为零，两个摘要相同且非空。其中甚至包含 `sp500_equity_option_analytics` 中被 `prediction_admissibility` 判为不合格的 140 行。因为它们都相对于同一个 `expected_keys` 计算，即模型族自身适配器准备的数据框，预测若把自己声明的资产范围缩窄，仍会在所有这些检查中自洽。针对声明范围的比较由 `prediction_admissibility` 承担，如今相应结果记录在它的列中。
        coverage = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT prediction_hash, status, n_folds_expected, n_missing, n_extra, "
                "n_duplicates, expected_key_digest, actual_key_digest FROM prediction_coverage"
            )
        }
        folds = dict(
            db.execute("SELECT prediction_hash, COUNT(*) FROM fold_metrics GROUP BY 1").fetchall()
        )
    short: dict[str, str] = {}
    for member in wanted:
        if member not in coverage:
            # 不在这里报告。完全没有覆盖记录，不能证明运行中断。覆盖功能是后来迁移时才加入的，所以早于迁移生成的登记库，或仅写指标而不写覆盖记录的生成端，都会在预测集本身完整时留下缺行。在 etfs 中实测，这类成员共 40 个，全部既有 `prediction_sets` 行，也有 Parquet 文件。`predictions_without_coverage` 把它们作为证据缺口单独报告。
            continue
        status, expected, n_missing, n_extra, n_duplicates, want_digest, got_digest = coverage[
            member
        ]
        actual = folds.get(member, 0)
        artifact = predictions_dir / member / "predictions.parquet"
        gaps = [
            f"{count} {name}"
            for count, name in (
                (n_missing, "missing"),
                (n_extra, "extra"),
                (n_duplicates, "duplicate"),
            )
            if count
        ]
        if gaps:
            short[member] = "coverage " + ", ".join(gaps) + " key(s)"
        elif want_digest != got_digest:
            short[member] = "coverage key set differs from the expected one"
        elif status != "complete":
            short[member] = f"coverage {status}"
        elif expected is not None and actual != expected:
            short[member] = f"{actual} of {expected} folds scored"
        elif not artifact.is_file():
            short[member] = "no predictions.parquet"
    return short


def predictions_without_coverage(case_dir: Path, hashes: Iterable[str]) -> set[str]:
    # 中文说明
    # 查找 ``hashes`` 中登记库没有对应 ``prediction_coverage`` 行的成员。
    #
    # 与 :func:`incompletely_registered_predictions` 分开处理，因为两种情形看起来相似，却需要相反的处理。已有覆盖行但状态并非 ``complete``，或实际折数少于该行声明的预期数，说明运行中途停止，不能排名。完全缺行则意味着证据不足：``prediction_coverage`` 由后续迁移引入，更早写入的登记库，或只写指标、不写覆盖的生成端，都可能在数据集完整时缺这一行。etfs 中实测的全部 40 个此类成员，既有 ``prediction_sets`` 行，又有 Parquet 文件。
    #
    # 应报告这些成员，但不能因此拒绝。若登记库或表不存在，返回空集；二者缺失均不能证明某个具体成员有问题。
    """Which of ``hashes`` the registry holds no ``prediction_coverage`` row for.

    Separated from :func:`incompletely_registered_predictions` because the two look alike and
    call for opposite responses. A coverage row that says something other than ``complete``, or
    a fold count short of what that row declares expected, is a run that stopped part way and
    must not be ranked. An absent row is a gap in the evidence: ``prediction_coverage`` arrived
    as a later migration, so a registry written before it - or a producer that wrote metrics
    without it - leaves the row missing while the prediction set itself is whole. Measured on
    etfs, where all 40 such members had both their ``prediction_sets`` row and their parquet.

    Report these; do not refuse on them. Returns an empty set where the registry or the table is
    absent, since neither says anything about a particular member.
    """
    db_path = Path(case_dir) / "run_log" / "registry.db"
    wanted = set(hashes)
    if not wanted or not db_path.is_file():
        return set()
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_coverage'"
        ).fetchone():
            return set()
        covered = {row[0] for row in db.execute("SELECT prediction_hash FROM prediction_coverage")}
    return wanted - covered


def prediction_members_in_force(
    study,
    case_dir: Path | None = None,
    *,
    candidates: Iterable[str] | None = None,
) -> tuple[frozenset[str] | None, list[str]]:
    # 中文说明
    # 返回登记库的在用总体目前发布的全部预测集，以及要打印的说明。
    #
    # 下游遍历不预先指定取用哪些模型族，而是对所有合格者排名。因此这里所问不同于 `declared_population_members` 所问的“这些声明的名称是否能解析”，而是“哪些成员目前实际有效”。回答分两步，两者缺一不可。
    #
    # 已发布总体不可变，每一代仍可读取，因此若直接从登记库构造候选池，重新拟合的配置会被计算两次：读取路径完全未按更替关系过滤（`case_studies/utils/registry/queries.py` 里一次 ``supersed`` 都没出现），看似不同的已发布领先者，实际独立策略数就会更少。通过 `OfficialPopulation.one` 解析每个已发布名称，能取到尚未被替代的那一代；若更替链分叉则拒绝，不会猜测。但随后仍须减去已退役的成员，因为缩小范围的运行或预览会把当日目录中可见的项目冻结为自己的快照，并以自己的名称永久有效。若只取并集，一个已经退役的世代又会通过仍列出它的冻结名称重新入池。
    #
    # 如果有成员已登记但未完成，则根据 :func:`incompletely_registered_predictions` 的规则拒绝。用于筛选的候选池不能保留那些只按少于要求的折数评分的成员。
    #
    # ``candidates`` 表示调用方实际能处理的成员。传入它是核查本次候选池和扫描整座登记库之间的区别。若不传，就会读取每个标签的全部已发布成员。以 ``nasdaq100_microstructure/14_backtest`` 为例，涉及 784 个成员、94.3 GB 的 ``predictions.parquet``，每个耗时 11.0 秒，**首次回测前就花了 8,608 秒**。而真正参与遍历的只有 162 个，另外 537 个属于本次运行根本不会评测的 ``fwd_ret_60m``、``fwd_ret_5m`` 和 ``fwd_dir_15m``。68% 的读取是针对调用方早已排除的记录，且该单元所有 ``print`` 都在本函数返回之后，观察者会有两个半小时看不到任何输出。
    #
    # 缩小范围后，凡本次可能选中的成员仍要通过原先的每一项检查，包括下方的拒绝规则。省去的是对本次根本不可能使用的成员做检查。有一点确实会改变：若未完成的成员属于本次不遍历的标签，它将不再导致本次运行被拒绝。拒绝规则是为了保护选拔结果，而不可能入选的成员无法影响结果；过去的中止只是偶然提前暴露了登记库问题。真正遍历那个标签的任务仍会拒绝。
    #
    # 若登记库尚未发布任何总体，例如测试夹具或读者新克隆的仓库，没有可据以筛选的声明，则返回 ``None`` 及一条说明。这里选择 ``None`` 而非空集，因为调用方会把结果直接传给 ``prediction_hashes`` 参数，该参数把 ``None`` 解释为不限制范围；空集则会把“没有可用的筛选依据”变成“没有任何成员合格”，导致零候选池被当成普通结果。
    """Every prediction set the registry's populations currently publish, and the notes to print.

    A downstream sweep does not name the families it draws from - it ranks whatever is
    admissible - so the question here is not `declared_population_members`' "did these declared
    names resolve" but "which members are in force at all". The answer takes two steps and
    neither is enough alone.

    A population is immutable and every generation stays readable, so a candidate pool built
    straight from the registry counts a refitted configuration twice: nothing in the read path
    filters on supersession (`case_studies/utils/registry/queries.py` contains no occurrence of
    ``supersed``), and the published leaders are then fewer distinct strategies than they look.
    Resolving each published name through `OfficialPopulation.one` takes the generation nothing
    supersedes - it refuses rather than guesses if a chain has forked. Subtracting the retired
    members is still needed after that, because a narrowed or preview run freezes its own
    snapshot of whatever the catalog held that day and stays in force under its own name
    forever, so the union alone hands a retired generation back through the frozen name that
    still lists it.

    Refuses if any member is registered but unfinished, by the rule
    :func:`incompletely_registered_predictions` applies - a pool that is selected from cannot
    carry a member scored over fewer folds than it was asked for.

    ``candidates`` is the members the caller can actually act on, and passing it is the
    difference between checking a sweep's own pool and checking the registry. Without it this
    reads every published member of every label: on ``nasdaq100_microstructure/14_backtest``
    that was 784 members, 94.3 GB of ``predictions.parquet`` at 11.0 s each, **8,608 s before
    the first backtest** - and the run then swept 162 of them, because the other 537 belong to
    ``fwd_ret_60m``, ``fwd_ret_5m`` and ``fwd_dir_15m``, which that run can never sweep. 68% of
    the reads were for rows the caller had already excluded, and every ``print`` in the cell is
    after this returns, so a watcher sees nothing for two and a half hours.

    It narrows the scope, not the checks. Every member the caller could select is still asked
    every question it was asked before, including the refusal below - what goes away is asking
    them of members this run cannot reach. One thing does change: an unfinished member under a
    label this run does not sweep no longer refuses the run. That refusal protects a selection,
    and a member that cannot be selected cannot corrupt one; it was an incidental early warning
    about the registry, not a guarantee about the run, and the sweep that does read that label
    still refuses.

    Returns ``None`` and a note where the registry publishes no populations - a fixture or a
    reader's clean clone, where there is no declaration to filter against. ``None`` rather than
    an empty set because these callers pass the result straight to a ``prediction_hashes``
    parameter that already reads ``None`` as unscoped, and because an empty set there would turn
    "nothing to filter by" into "nothing is admissible" - a candidate pool of zero reported as
    an ordinary result.
    """
    from case_studies.research import (
        OfficialPopulation,
        published_population_names_at,
        superseded_members_at,
    )

    # 这里要查的是当前研究实际读取的登记库，只有标准档才位于 `study.root`。预览时 `root` 仍指向案例目录，结果却写入别处，因此若查询它就会得到标准档的总体。于是预览拿 866 个自己一个也没有的哈希筛选自身的预测集，使一个有 247 个预测集的登记库显示“未找到预测”（"No predictions found"），而按本函数约定，这种没有适用总体的状态应返回 None。`declared_population_members` 出于同样原因接受目录参数，这里过去却只接收 study。实测日期为 2026-09-06。
    root = case_dir if case_dir is not None else study.root
    names = sorted(published_population_names_at(root))
    if not names:
        return None, [
            f"{root} publishes no official populations, so no supersession filter is "
            "applied: the candidate pool rests on catalog admissibility alone."
        ]
    published: set[str] = set()
    for name in names:
        published.update(OfficialPopulation.one(study, name=name).members)
    members = frozenset(published - superseded_members_at(root))
    if candidates is not None:
        members = members & frozenset(candidates)

    # 总体在其成员拟合前就已写下，因此成员当前有效并不代表它已完成。这里的每个调用方都会对返回对象排名并从中挑选。未完成成员只在已完成的折上得分，窗口越短通常越容易，偏差因此会把它推向排行榜前列。必须拒绝，否则任何绕过该成员的排名都等同于改变了候选池却未说明。
    short = incompletely_registered_predictions(root, members)
    if short:
        named = ", ".join(f"{member}: {why}" for member, why in sorted(short.items())[:5])
        raise RuntimeError(
            f"{len(short)} member(s) of the populations in force are registered but "
            f"unfinished: {named}. Selecting from this pool would compare a partial run "
            "against complete ones."
        )
    uncovered = predictions_without_coverage(study.root, members)
    notes = (
        [
            f"{len(uncovered):,} of {len(members):,} members carry no prediction_coverage row. "
            "They are ranked; the gap is in the registry, not in the run. A member that does "
            "carry one is not thereby shown to cover the cross-section its peers ranked - that "
            "row compares a prediction against the keys its own family's adapter prepared, and "
            "the declared-universe comparison is the one recorded in prediction_admissibility."
        ]
        if uncovered
        else []
    )

    # 上方的登记库检查只问是否存在完整性记录。这里核查产物是否确实齐备，也覆盖 `ic_n_days` 无法察觉的品种维度。如果一个成员只对横截面中的一部分品种打分，就应从候选池剔除，不能与其他成员同列排名。原因与上方拒绝未完成成员相同：较窄的样本更容易获得成绩，误差会将它推向排行榜前列。这里选择剔除而非中止，因为这属于模型自身的特性，去掉它仍可对其余池成员排名。但必须逐一列明被剔除的成员及其缺口，不可静默处理。以缩减档登记的运行在这里没有分母，因此既不测量也不剔除，但仍会报告，因为“未检查”和“通过”是两种状态，而说明文字是唯一区分它们的地方。
    reduced = _reduced_tier_members(root, members)
    if reduced:
        notes.append(
            f"{len(reduced):,} of {len(members):,} members were not measured for "
            f"cross-sectional coverage: {sorted(reduced.values())[0]}. They are ranked."
        )
    from case_studies.utils.coverage import BACKTEST_COVERAGE_MINIMUM

    measured, unevaluable = measure_prediction_cross_sections(
        root, [member for member in members if member not in reduced], case_study=study.case_study
    )
    short = {
        phash: report.summary()
        for phash, report in measured.items()
        if report.accountable_coverage < BACKTEST_COVERAGE_MINIMUM
    }
    short.update(unevaluable)
    if short:
        members = frozenset(members - short.keys())
        listed = "; ".join(
            f"{member} {reason.splitlines()[0]}" for member, reason in sorted(short.items())[:5]
        )
        more = f" (+{len(short) - 5} more)" if len(short) > 5 else ""
        notes.append(
            f"{len(short):,} member(s) were dropped from the candidate pool for covering less "
            f"than the cross-section their feature panels offered them: {listed}{more}"
        )
    notes.extend(
        record_prediction_admissibility(root, admitted=members, short=short, measured=measured)
    )
    if not members:
        raise RuntimeError(
            f"every member of the populations in force at {root} was dropped for incomplete "
            f"cross-sectional coverage ({len(short)} of them). There is nothing left to rank, "
            "and ranking the survivors of a universe filter against each other would not be a "
            f"comparison. Reasons:\n" + "\n".join(sorted(short.values()))
        )
    return members, notes


def record_prediction_admissibility(
    root: Path | str,
    *,
    admitted: Iterable[str],
    short: Mapping[str, str],
    measured: Mapping[str, CrossSectionReport] | None = None,
) -> list[str]:
    # 中文说明
    # 记录这次测量得出的结论，让解析器可以直接读取。
    #
    # 遍历会用提供给每个成员的特征面板核对其预测覆盖。用来选出案例代表策略的解析器却做不到：`full_coverage_prediction_sql` 的门槛只数决策日。如果某个模型族每日都评分，但只覆盖半个资产池，天数仍会达标，排名的横截面却更窄。于是解析规则比遍历规则宽松，连遍历拒绝回测的预测也可能成为该案例的代表。
    #
    # 若在解析器内重新计算，每执行一份策略分析笔记本都要再付出一次遍历的启动成本，还会留下两份靠人工查看才知是否一致的实现，而这种安排正是以前产生分歧的原因。这里把答案记在二者都能读取的地方。
    #
    # 只写入真正测量过的成员。本次遍历没有触及的成员不产生记录，不能视为已获准。:func:`selectable_validation_candidates` 只剔除明确记录为不合格的成员。因此从未被遍历的登记库保留原有候选池，登记动作本身也不会清空候选池。
    #
    # 返回说明，不拒绝运行。读者的克隆以只读方式打开登记库是正常情况，遍历自身的结果也不依赖能否成功写入这份记录。
    """Write down what this measurement found, so the resolver reads it instead of guessing.

    The sweep charges every member against the feature panel it was offered. The carrier
    resolver cannot: `full_coverage_prediction_sql`'s bar counts decision days, and a family
    that scores every day for half the universe ties the day count while ranking a narrower
    cross-section. So the resolver was the looser of the two rules and a prediction the sweep
    refused to backtest could still carry the case study.

    Recomputing the check inside the resolver would pay the sweep's startup cost once per
    strategy-analysis notebook and leave two implementations agreeing by inspection, which is
    the arrangement that produced the divergence. This records the answer where both can read
    it.

    Only measured members are written. A member this sweep did not reach is absent rather than
    admitted, and :func:`selectable_validation_candidates` drops only what is recorded as NOT
    admitted - so a registry nothing has swept keeps exactly the pool it has today, and the
    record can never empty a pool on its own.

    Returns notes, not a refusal. A registry opened read-only is a normal state for a reader's
    clone, and the sweep's own result does not depend on the record being written.
    """
    from datetime import UTC, datetime

    from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL, _migrate_registry

    admitted = sorted(set(admitted))
    if not admitted and not short:
        return []
    db_path = Path(root) / "run_log" / "registry.db"
    if not db_path.is_file():
        return []
    recorded_at = datetime.now(UTC).isoformat()
    commit = _git_commit_or_none()
    measured = measured or {}

    def counts(member: str) -> tuple[int | None, ...]:
        # 中文说明
        # 将声明的分母和实际交付的分子并列记录。若未测量则均为空。
        #
        # 没有报告的成员，即根本无法评估覆盖范围的成员，写入空值。分子分母均为零仍表示“已测量，声明零且交付零”，这与“从未测量”不同。
        """The declared denominator beside the delivered numerator, or nulls if unmeasured.

        A member with no report - one whose coverage could not be evaluated at all - stores
        nulls rather than zeros: zero delivered out of zero declared is a measurement, and
        "this was never measured" is not.
        """
        report = measured.get(member)
        if report is None:
            return (None, None, None, None, None)
        return (
            report.expected,
            report.delivered,
            report.achievable,
            report.delivered_achievable,
            report.entities_declared,
        )

    rows = [(member, 1, None, recorded_at, commit, *counts(member)) for member in admitted]
    rows += [
        (member, 0, reason, recorded_at, commit, *counts(member))
        for member, reason in sorted(short.items())
    ]
    try:
        with closing(sqlite3.connect(str(db_path))) as db:
            db.executescript(REGISTRY_SCHEMA_SQL)
            _migrate_registry(db)
            db.executemany(
                "INSERT INTO prediction_admissibility "
                "(prediction_hash, admitted, reason, recorded_at, git_commit, "
                " n_declared, n_delivered, n_offered, n_delivered_offered, n_entities_declared) "
                "VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(prediction_hash) DO UPDATE SET "
                "admitted=excluded.admitted, reason=excluded.reason, "
                "recorded_at=excluded.recorded_at, git_commit=excluded.git_commit, "
                "n_declared=excluded.n_declared, n_delivered=excluded.n_delivered, "
                "n_offered=excluded.n_offered, "
                "n_delivered_offered=excluded.n_delivered_offered, "
                "n_entities_declared=excluded.n_entities_declared",
                rows,
            )
            db.commit()
    except sqlite3.Error as failure:
        return [
            f"the cross-sectional coverage result was not recorded in {db_path}: {failure}. "
            "The pool this run selects from is unaffected; the carrier resolver will fall back "
            "to its own weaker bar for these members."
        ]
    return []


def predictions_the_sweep_refused(case_dir: Path | str) -> dict[str, str]:
    # 中文说明
    # 返回遍历实际测量并剔除的成员，以及当时给出的理由。
    #
    # 这里对应 :func:`record_prediction_admissibility` 写入的结果中未获准的那部分。记录缺失不等于获准：从未被任何遍历测量的成员在这里没有行；调用方应保留其原状，不能把沉默认作肯定或否定。登记库或表不存在时返回空映射。这会出现在测试夹具、新克隆的仓库，或上一次遍历早于该表引入的登记库中。
    """Members a sweep measured and dropped, with the reason it gave.

    The complement of what :func:`record_prediction_admissibility` writes. Absence is not
    admission: a member no sweep has measured has no row here, and a caller must leave it
    where it is rather than treat the silence as either answer. Returns an empty mapping
    where the registry, or the table, does not exist - which is a fixture, a reader's clean
    clone, or a registry last swept before the table did.
    """
    db_path = Path(case_dir) / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_admissibility'"
        ).fetchone():
            return {}
        return {
            row[0]: row[1] or "measured short of the cross-section its feature panels offered"
            for row in db.execute(
                "SELECT prediction_hash, reason FROM prediction_admissibility WHERE admitted = 0"
            )
        }


def _git_commit_or_none() -> str | None:
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _reduced_tier_members(
    case_dir: Path | str,
    members: Iterable[str],
) -> dict[str, str]:
    # 中文说明
    # 返回以缩减档登记的成员；这里没有适合衡量其覆盖范围的分母。
    #
    # ``undercovered_prediction_members`` 用案例的特征面板作为分母，但缩减运行实际收到的并非整张面板。``Study.activate`` 会将标准案例目录的 ``features`` 和 ``labels`` 以符号链接映射到预览工作区，因此通过这些链接读出的都是完整资产池，运行实际获得的却只是其中一部分。2026-09-09 对 ``~/ml4t/artifacts/smoke/etfs/.preview/etfs`` 实测：247 个成员，面板有 100 只 ETF，而缩减设置从 ``max_symbols: 8`` 一直到只使用五只。相对于整张面板，247 个成员全都不足，最终被全部剔除，并报“没有剩余对象可排名”（"nothing left to rank"）。于是程序在每个阶段前执行的冒烟测试，会把完全遵照要求执行的运行判为失败。
    #
    # **以执行档为准。** 对 ``linear``、``gbm``、``tabular_dl``，``input_data_spec`` 包含 ``max_symbols`` 和 ``symbols``；对 ``deep_learning``、``latent_factors``，它却采用完全不同的 ``{files, input_digest, version}`` 结构，根本没有资产池声明。按规格读取缩减，只能衡量三个模型族，另两个会被悄然跳过。若为后两族加入资产池字段，又会改写整体参与哈希的 ``computation``，导致它们此前登记的所有运行重新计算标识。``execution_tier`` 直接位于训练记录中，本就是缩减运行对自身的声明，且适用于所有模型族。
    #
    # 把这些成员返回，是为了让调用方说明它们未经测量，而非将它们标为覆盖不足。覆盖不足意味着丢掉已收到的行，缩减运行从未收到那些行。没有执行档的记录按标准档处理，与该列加入前的含义一致。
    """Members registered at a reduced tier, whose coverage has no denominator here.

    ``undercovered_prediction_members`` charges a member against the case study's feature
    panel, and a reduced run was not offered that panel. ``Study.activate`` symlinks
    ``features`` and ``labels`` from the canonical case directory into the preview
    workspace, so both read the full universe while the run was handed a fraction of it.
    Measured 2026-09-09 on ``~/ml4t/artifacts/smoke/etfs/.preview/etfs``: 247 members, a
    100-ETF panel, and reductions from ``max_symbols: 8`` down to five names. Charged
    against the panel every one reads short, all 247 are dropped and the pool raises
    "nothing left to rank" - the smoke run this program takes before every stage fails on
    runs that did exactly what they were told.

    **The tier and not the spec.** ``input_data_spec`` carries ``max_symbols`` and
    ``symbols`` for ``linear``, ``gbm`` and ``tabular_dl``, and for ``deep_learning`` and
    ``latent_factors`` it is a different shape entirely - ``{files, input_digest, version}``
    - which declares no universe at all. Reading the reduction out of the spec would
    therefore measure three families and silently skip two, and giving those two a universe
    key would rewrite ``computation``, which is hashed whole, and re-price every run they
    have ever registered. ``execution_tier`` is on the training row, is already part of what
    a reduced run declares about itself, and is true for every family.

    Returned so the caller can say these went unmeasured, and not returned as short: short
    means the run lost rows it was given, and a reduced run was never given them. A row with
    no tier is canonical - that is what the column meant before it was added.
    """
    case_dir = Path(case_dir)
    db_path = case_dir / "run_log" / "registry.db"
    wanted = list(members)
    if not wanted or not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        placeholders = ",".join("?" * len(wanted))
        rows = db.execute(
            f"""SELECT p.prediction_hash, t.execution_tier
                FROM prediction_sets p JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash IN ({placeholders})""",
            wanted,
        ).fetchall()
    return {
        phash: (
            f"registered at execution tier {tier!r}, which is offered a reduced universe "
            "while the feature panel beside it is the canonical one"
        )
        for phash, tier in rows
        if tier is not None and tier != "canonical"
    }


def _declared_folds(spec_json: str | None) -> tuple[int, ...] | None:
    # 中文说明
    # 返回训练规格声明实际执行过的折编号，若未声明则为 ``None``。
    #
    # 采用 ``None`` 而非空元组，是因为缺少 ``computation.cv.folds`` 的规格并未对折维度作任何声明。这种情况下调用方应回退使用配置，不能拿空集合当测量依据。
    """The fold indices a training spec says it ran, or ``None`` when it says nothing.

    ``None`` and not an empty tuple: a spec that carries no ``computation.cv.folds`` makes
    no claim about its fold axis, and the caller must then fall back to the configuration
    rather than measure against nothing.
    """
    if not spec_json:
        return None
    try:
        cv = json.loads(spec_json).get("computation", {}).get("cv", {})
    except (TypeError, ValueError):
        return None
    declared = cv.get("folds") if isinstance(cv, dict) else None
    if not isinstance(declared, list):
        return None
    indices = [
        int(entry["fold"])
        for entry in declared
        if isinstance(entry, dict) and isinstance(entry.get("fold"), int)
    ]
    return tuple(sorted(set(indices))) or None


def _persistent_panel_entities(
    spec_json: str | None,
    panel: pl.DataFrame,
    *,
    family: str,
    config: str,
) -> dict[int, list[str]] | None:
    # 中文说明
    # 返回各折的面板构建器接纳的实体；若全部接纳，返回 ``None``。
    #
    # 只有 ``latent_factors.PERSISTENT_PANEL_MODELS`` 中的模型构造稠密面板，也只有它们会在拟合前拒绝实体。对其余模型，答案都是“全部接纳”，即 ``None``，原检查规则保持不变。
    #
    # 本函数重新计算接纳集合，因为成员没有记录这项声明：``predictions.parquet`` 旁没有伴随文件说明模型收到了哪些实体。之所以可可靠地重算，是因为规则只定义了一次：``prepare_panel_data`` 本身就调用 ``eligible_persistent_entities``，因此本函数给出的答案与构建器一致。重算的成本也很小：每折对面板做一次分组，相比之下函数原本对每个成员就要读取 120 MB 的 Parquet。其他配置的成员都不执行此项重算。
    """The entities each fold's panel builder admitted, or ``None`` when all of them are.

    Only the models in ``latent_factors.PERSISTENT_PANEL_MODELS`` build a dense panel, and
    only they refuse an entity before the fit sees it. For everything else the answer is
    "all of them", which is what ``None`` says, and the guard is unchanged.

    The admitted set is recomputed here rather than read from the member, because the member
    records no such declaration - there is no sidecar beside ``predictions.parquet`` saying
    what it was handed. Recomputing is sound only because the rule has one definition:
    ``eligible_persistent_entities`` is the function ``prepare_panel_data`` itself calls, so
    this cannot answer a question the builder would answer differently. It is also cheap -
    a group-by over the panel per fold, against the 120 MB parquet read this function is
    already doing per member - and it runs for no member of any other config.
    """
    # 在此处导入，与下方导入 `coverage` 的原因相同：`coverage` 也会从本模块导入；若将任一导入放在模块顶层，便会形成循环。
    from case_studies.utils.coverage import _normalize_time
    from case_studies.utils.persistent_panel import (
        PERSISTENT_PANEL_MODELS,
        eligible_persistent_entities,
    )

    if family != "latent_factors" or config not in PERSISTENT_PANEL_MODELS:
        return None
    if not spec_json:
        return None
    try:
        folds = json.loads(spec_json).get("computation", {}).get("cv", {}).get("folds")
    except (TypeError, ValueError):
        return None
    if not isinstance(folds, list):
        return None

    session = _normalize_time(panel.get_column("session"))
    keys = panel.select(pl.col("entity").cast(pl.String)).with_columns(session.alias("session"))
    admitted: dict[int, list[str]] = {}
    for entry in folds:
        if not isinstance(entry, dict) or not isinstance(entry.get("fold"), int):
            continue
        start, end = entry.get("train_start"), entry.get("train_end")
        if not isinstance(start, str) or not isinstance(end, str):
            # 若某一折未声明训练窗口，就无法缩小该折的考核范围。若猜测一个训练窗口，就会用一个从未声明的分母来考核该成员。
            return None
        window = keys.filter(
            (pl.col("session") >= _parse_declared(start))
            & (pl.col("session") <= _parse_declared(end))
        )
        if window.is_empty():
            return None
        admitted[int(entry["fold"])] = (
            eligible_persistent_entities(window, entity_col="entity", date_col="session")
            .get_column("entity")
            .to_list()
        )
    return admitted or None


def _parse_declared(stamp: str) -> datetime:
    # 中文说明
    # 把规格声明的折边界转换为无时区 datetime，与 ``_normalize_time`` 的形式匹配。
    """A spec's declared fold boundary as a naive datetime, matching ``_normalize_time``."""
    parsed = datetime.fromisoformat(stamp)
    return parsed.replace(tzinfo=None) if parsed.tzinfo is not None else parsed


def undercovered_prediction_members(
    root: Path,
    members: Iterable[str],
    *,
    case_study: str,
    minimum: float | None = None,
) -> dict[str, str]:
    # 中文说明
    # 找出目前有效但对所获横截面的覆盖不足的成员。
    #
    # 本函数按阈值筛选 :func:`measure_prediction_cross_sections` 的测量结果，具体数值由后者提供。单独保留本函数，是因为多数调用方需要的是是否达到阈值，而本函数返回的理由字符串也是拒绝时打印的内容。
    #
    # 上面的 ``full_coverage_prediction_sql`` 提出类似的问题，不过它按相对标准判断：保留 ``ic_n_days`` 等于同一模型族、同一标签最大值的行。若缺口对所有候选的影响相同，该规则就看不到；若缺口发生在*品种*维度，更是无从得知，因为 ``ic_n_days`` 数的是决策日期。如果某一模型族对半个资产池的每个日期评分，它的日期数仍然与最大值相同，会和覆盖全部资产池的模型族同场排名。
    #
    # 这里改为读取产物：对每个成员，将实际交付的 ``(symbol,
    # timestamp)`` 对与标签声明的集合比较，并根据特征面板实际提供的对象缩小范围。因此只追究模型丢掉的行，不要求它交付从未收到的行。未达标的成员以 ``{hash: reason}`` 返回，全部完整则返回空映射。
    #
    # 若无法评估某个成员的覆盖情况，也将其列为不足。``coverage.py`` 对自身规则的说明也是如此。
    """Which in-force members cover too little of the cross-section they were offered.

    The filter over :func:`measure_prediction_cross_sections`, which is where the numbers
    are. Kept as its own function because the threshold is the thing most callers want and
    because the reason strings it returns are what the refusal prints.

    ``full_coverage_prediction_sql`` above asks the same kind of question and asks it
    relatively: keep the rows whose ``ic_n_days`` ties the maximum for their family and
    label. A shortfall that moves every candidate the same way is invisible to it, and a
    shortfall along the *symbol* axis is invisible to it twice over, because
    ``ic_n_days`` counts decision dates. A family that scores every date for half the
    universe ties the maximum and ranks against families that scored all of it.

    This reads the artifacts instead: for each member, the delivered ``(symbol,
    timestamp)`` pairs against the ones its label declares, narrowed to the ones the
    feature panels offered so a family is charged for what it lost and not for what it
    was never given. Returns ``{hash: reason}`` for the members that fall short, empty
    when every member is whole.

    A member whose coverage cannot be evaluated is returned as short rather than passed,
    which is the rule ``coverage.py`` states about itself.
    """
    # 将导入置于此处。`coverage` 会从本模块导入 `_first_present` 和 `_is_finite`，放在模块顶层会形成循环导入。
    from case_studies.utils.coverage import BACKTEST_COVERAGE_MINIMUM

    threshold = BACKTEST_COVERAGE_MINIMUM if minimum is None else minimum
    measured, unevaluable = measure_prediction_cross_sections(root, members, case_study=case_study)
    short = {
        phash: report.summary()
        for phash, report in measured.items()
        if report.accountable_coverage < threshold
    }
    short.update(unevaluable)
    return short


def measure_prediction_cross_sections(
    root: Path,
    members: Iterable[str],
    *,
    case_study: str,
) -> tuple[dict[str, CrossSectionReport], dict[str, str]]:
    # 中文说明
    # 将各成员实际交付的横截面与其标签声明的横截面比较。
    #
    # 返回可测量成员的报告，以及无法测量其余成员的原因。将测量与阈值判定拆开，才能把数值传给 :func:`record_prediction_admissibility`；登记库只有那里保存声明的分母。``prediction_coverage.n_expected`` 并不是这个分母：它是模型族适配器根据自己准备的分折输入构造的，只能说明模型交付了自己计划交付的内容。这两种描述可同时适用于同一批预测，却得出悬殊的结果。在 ``sp500_equity_option_analytics`` 中，本测量判为不合格的 140 个成员全部有 ``prediction_coverage`` 记录，状态为 ``complete``、``n_missing = 0``，该记录的 ``n_expected`` 恰是这里已经缩小的分子。
    #
    # 同样测量获准成员，并返回它们的报告。读者若要比较 126,458 和 248,460，既需要查看未通过成员的记录，也需要查看通过成员的记录。
    """Every member's delivered cross-section against the one its label declares.

    Returns the reports for the members it could measure, and the reasons for the ones it
    could not. Separated from the threshold so the numbers reach
    :func:`record_prediction_admissibility`, which is the only place in the registry that
    holds the declared denominator. ``prediction_coverage.n_expected`` is not it: that column
    is built by the model family's own adapter from its own prepared fold inputs, so it says
    the model produced what it set out to produce. The two are true of the same predictions
    and disagree hard - on ``sp500_equity_option_analytics`` all 140 members this measurement
    rules inadmissible carry a ``prediction_coverage`` row reading ``complete`` with
    ``n_missing = 0``, whose ``n_expected`` is exactly the narrowed numerator here.

    Admitted members are measured too, and their reports are returned: a reader comparing
    126,458 against 248,460 needs the row for a member that passed as much as for one that
    did not.
    """
    # 将导入置于此处。`coverage` 会从本模块导入 `_first_present` 和 `_is_finite`，放在模块顶层会形成循环导入。
    from case_studies.utils.coverage import (
        CoverageError,
        check_prediction_cross_section,
        feature_panel_keys,
    )

    root = Path(root)
    db_path = root / "run_log" / "registry.db"
    wanted = list(members)
    if not wanted or not db_path.is_file():
        return {}, {}

    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        placeholders = ",".join("?" * len(wanted))
        # `training_runs` 没有 `case_study` 列。每个登记库只属于一个案例，因此案例标识是所读目录的属性。过去试图在此查询这一列，会在每个非空登记库上触发 `sqlite3.OperationalError`，也就是说，凡是有内容可查的调用都会出错。
        rows = db.execute(
            f"""SELECT p.prediction_hash, p.split, t.label, t.family, t.config_name, t.spec_json
                FROM prediction_sets p JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash IN ({placeholders})""",
            wanted,
        ).fetchall()

    # 采用特征面板作为基准，而非各运行自己的 `expected_prediction_keys`。拟合前，每次运行都会声明自己的键构建器认为能够评分的键。以该声明为分母很有诱惑力：序列模型不能给短于回看期的窗口评分，因此其声明的集合按构造就小于面板；若按整张面板测量，看似让模型为预热期负责。
    #
    # 2026-09-09 在 sp500_equity_option_analytics/fwd_ret_10d/validation 上对照财务特征面板实测，每个模型族取一组：
    #
    # 模型族                可核算比例    从未评分的品种    部分日期评分的品种
    # linear                   100.0%             1                 302
    # gbm                      100.0%             1                 302
    # tabular_dl               100.0%             1                 302
    # latent_factors            91.3%            72                 239
    # deep_learning             65.0%           262                  45
    #
    # 预热期会表现为“部分日期获评分”，deep_learning 有 45 个这样的品种。但它在 548 个品种中有 262 个从未评分：它只给 286 个品种组成的横截面排名，而 gbm 对 548 个品种排名，两者的夏普比率无法直接比较。若与其自身声明相比，则会显示覆盖完整，因为那 262 个品种正是在声明集合里已被删去。这也不是陈旧产物所致：#857 将序列窗口对齐日历后登记的运行覆盖比例仍为 64.9%。
    #
    # `coverage.py` 中的 `feature_panel_keys` 是该分母唯一的实现。以前有两份：`load_backtest_predictions` 会在加载时按相同方法测量覆盖范围，旧注释还要求两者一致。实际上两者根本没有机会不一致，因为整个仓库没有任何地方调用那个函数。它的排除条件看起来已实施，却从未产生作用，所以后来删除了。第二套分母只有在确实有代码调用时才值得维护。
    # 折维度取自运行自身的规格。`declared_sessions` 从 `config/setup.yaml` 读取折窗口，该配置列出所有配置好的折，不管这次运行实际要求执行哪些。如果只拟合其中一部分，按配置就会为那些从未要求产生的折问责。目前每个标准运行都声明完整列表，因此缩小范围对它们没有影响。真正触发缩小的形式是 `splits[:MAX_FOLDS]`，它出现在三个案例中。品种维度仍以面板为准，因此模型族若在实际执行的折内丢掉品种，仍须计入缺口。
    panel = feature_panel_keys(root)
    measured: dict[str, CrossSectionReport] = {}
    unevaluable: dict[str, str] = {}
    for phash, split, label, family, config, spec_json in rows:
        path = root / "run_log" / "predictions" / phash / "predictions.parquet"
        if not path.is_file():
            continue

        try:
            report = check_prediction_cross_section(
                pl.read_parquet(path),
                case_study,
                label,
                split=split,
                case_dir=root,
                input_panel=panel,
                # 留出集只有一个窗口，`declared_cross_section` 将其标为 `fold=None`；而留出规格记录的是交叉验证构建器分配的整数编号，在 etfs 中为 8，在 sp500_options 中为 2。按该编号过滤会清空横截面，误报完整的留出成员无法评估，继而把它剔除。折维度只用于验证集；留出集只有一个窗口，且只有配置会声明它。
                folds=None if split == "holdout" else _declared_folds(spec_json),
                # 对于那个在拟合前由构建器缩窄范围的模型族，核对品种维度。其他成员均为 `None`，因此它们沿用原先的检查。
                eligible_entities=(
                    None
                    if split == "holdout"
                    else _persistent_panel_entities(spec_json, panel, family=family, config=config)
                ),
                source=f"{family}/{config}",
            )
        except CoverageError as exc:
            unevaluable[phash] = f"coverage could not be evaluated: {exc}"
            continue
        measured[phash] = report
    return measured, unevaluable


def full_coverage_prediction_sql(
    prediction_set_alias: str = "p",
    training_run_alias: str = "t",
    prediction_metric_alias: str = "pm",
    population_subquery: str | None = None,
) -> str:
    # 中文说明
    # 为每个模型族和标签保留覆盖范围最大记录的 SQL 条件。
    #
    # 即使每一折的 IC 都非 NULL，一个模型族内仍可能有某些检查点评估的决策日期少于其他检查点。将它们与覆盖完整的检查点比较或一起选择，会改变评估样本。因此仅保留 ``ic_n_days`` 等于同一 ``(split, family, label)`` 最大值的记录。如果提供 ``population_subquery``，则在明确锁定的预测总体内计算最大值，排除已退役的标识。
    #
    # 外层查询必须以所给别名联接 ``prediction_sets``、``training_runs`` 和 ``prediction_metrics``。返回的片段以 ``" AND "`` 开头。``population_subquery`` 所需的所有绑定参数都归外层查询管理。
    """SQL clause retaining the maximum-coverage rows for each family and label.

    A model family can contain checkpoints evaluated on fewer decision dates than
    its peers even when no fold-level IC is NULL. Comparing or selecting those
    rows against full-coverage checkpoints changes the evaluation sample. The
    eligible surface therefore keeps rows whose ``ic_n_days`` equals the maximum
    for the same ``(split, family, label)``. When ``population_subquery`` is
    supplied, that maximum is computed within the explicitly locked prediction
    population rather than across retired identities.

    The surrounding query must join ``prediction_sets``, ``training_runs``, and
    ``prediction_metrics`` under the supplied aliases. The returned fragment
    begins with ``" AND "``. Any bound parameters required by
    ``population_subquery`` belong to the surrounding query.
    """
    population_clause = ""
    if population_subquery is not None:
        population_clause = f" AND p_full.prediction_hash IN ({population_subquery})"
    return f"""
        AND {prediction_metric_alias}.ic_n_days IS NOT NULL
        AND {prediction_metric_alias}.ic_n_days = (
            SELECT MAX(pm_full.ic_n_days)
            FROM prediction_sets p_full
            JOIN training_runs t_full
              ON p_full.training_hash = t_full.training_hash
            JOIN prediction_metrics pm_full
              ON p_full.prediction_hash = pm_full.prediction_hash
            WHERE p_full.split = {prediction_set_alias}.split
              AND t_full.family = {training_run_alias}.family
              AND t_full.label = {training_run_alias}.label
              {population_clause}
        )
    """


def canonical_coverage_days(
    case_study: str,
    label: str,
    split: str,
    prediction_hash: str,
    case_dir: Path | None = None,
) -> int | None:
    # 中文说明
    # 统计预测集在 ``canonical_window`` 内*能够评分*的决策日期数。
    #
    # ``ic_n_days``（登记时存入 ``prediction_metrics``）会计入写入时传给指标函数的预测 Parquet 中的所有日期。当预测集早于某次交叉验证窗口变更，其中可能含有处于*当前* ``canonical_window`` 范围之外的日期。若多个预测集数据只因这些窗口外日期而不同，直接比较所存原始计数就会使 ``full_coverage_prediction_sql`` 排除一些与其他成员完全同样覆盖建模窗口的预测集。
    #
    # 这里从预测 Parquet 直接重算覆盖，以指定窗口为界，供 ``resolve_best_predictions`` / ``resolve_best_backtest_runs`` 的 ``coverage_window="canonical"`` 路径使用。
    #
    # **只有横截面能够评分的日期才计入。** 它要替代的是 ``ic_n_days``，该值统计 ``cross_sectional_ic_series`` 实际算出系数的日期数。只有至少 ``min_obs`` 个实体同时具有有限的预测值*和*有限的实现收益，该函数才不把当天记作空值。若只数“有行的日期”，某预测集即使有些日期只有两个可用品种，只要每天都有行就会被认作完整，实际计算 IC 的路径却会正确扣掉这些日期。这里恰要比较这两个计数。各案例调用点的 ``min_obs`` 都是 5。
    #
    # 若窗口、Parquet 或有效性规则所需的列不可用，返回 ``None``。调用方必须将其视为“无法评估”，不能理解成覆盖为零。
    """Count of a prediction set's *scorable* decision dates inside ``canonical_window``.

    ``ic_n_days`` (stored in ``prediction_metrics`` at registration time) counts every
    date in the predictions parquet passed to the metrics function at write time, which
    can include dates outside the *current* ``canonical_window`` when a prediction set
    predates a CV-window change. Comparing that raw stored count across prediction sets
    whose underlying arrays differ only by such out-of-window dates makes
    ``full_coverage_prediction_sql`` exclude sets that cover the modeling window
    identically to their peers.

    This recomputes coverage directly from the prediction parquet, bounded to the
    window, for use by the ``coverage_window="canonical"`` path of
    ``resolve_best_predictions`` / ``resolve_best_backtest_runs``.

    **A date counts only where its cross-section could be scored.** This stands in for
    ``ic_n_days``, which counts the days ``cross_sectional_ic_series`` actually produced
    a coefficient for, and that function nulls a day unless at least ``min_obs``
    entities carry a finite prediction *and* a finite realized return. Counting rows
    present would let a prediction set with a row every day but two usable names on some
    of them read as full coverage while the raw path correctly discounted it, and the
    two counts are compared against each other. ``min_obs`` is 5 at every case-study
    call site.

    Returns ``None`` when the window, the parquet, or the columns the validity rule
    needs are unavailable. Callers must treat that as "cannot evaluate", not as zero
    coverage.
    """
    from case_studies.utils.cv_window import canonical_window
    from utils.paths import get_case_study_dir

    window = canonical_window(case_study, label, split=split)
    if window is None:
        return None
    if case_dir is None:
        case_dir = get_case_study_dir(case_study)
    path = case_dir / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
    if not path.exists():
        return None
    cols = pl.scan_parquet(path).collect_schema().names()
    date_col = "timestamp" if "timestamp" in cols else ("date" if "date" in cols else None)
    if date_col is None:
        return None
    prediction_col = _first_present(cols, _PREDICTION_ALIASES)
    actual_col = _first_present(cols, _ACTUAL_ALIASES)
    if prediction_col is None or actual_col is None:
        return None
    entity_col = _first_present(cols, _ENTITY_ALIASES)

    selected = [date_col, prediction_col, actual_col] + ([entity_col] if entity_col else [])
    frame = pl.scan_parquet(path).select(selected).collect()
    if frame.is_empty():
        return 0

    # 在分组*前*转为日历日期。日内案例的这一列是 Datetime，一天内各时间戳均不相同；若先分组，会把同一决策日期计数多次，得到的数便不能和它所代表的逐日 `ic_n_days` 比较。
    if frame.schema[date_col] != pl.Date:
        try:
            frame = frame.with_columns(pl.col(date_col).cast(pl.Date))
        except pl.exceptions.PolarsError:
            # 名为 `timestamp` 的列若不表示日历日期，也属于“无法评估”，因此与其他类似情形一样返回 None，避免异常一路传给各调用方。
            return None

    lo, hi = window
    scorable = frame.filter(
        pl.col(date_col).is_between(lo, hi)
        & _is_finite(frame.schema[prediction_col], prediction_col)
        & _is_finite(frame.schema[actual_col], actual_col)
    )
    if scorable.is_empty():
        return 0
    # 横截面是实体集合，同日同一实体出现多次并不会增加横截面宽度。没有实体列时，只能用行数作为目前可得的近似。
    breadth = pl.col(entity_col).n_unique() if entity_col else pl.len()
    per_date = scorable.group_by(date_col).agg(
        breadth.alias("_breadth"),
        # 若某一侧在当日所有品种上均取相同值，秩相关便未定义；只看横截面宽度会误计 IC 序列返回空值的日期。采用 n_unique 而不计算方差，因为 Spearman 比较秩次，而常量列无论怎样衡量其离散程度也只有一种秩次。
        pl.col(prediction_col).n_unique().alias("_pred_levels"),
        pl.col(actual_col).n_unique().alias("_actual_levels"),
    )
    defined = (
        (per_date["_breadth"] >= IC_MIN_OBS)
        & (per_date["_pred_levels"] > 1)
        & (per_date["_actual_levels"] > 1)
    )
    return int(defined.sum())


def filter_active_model_rows(
    df: pl.DataFrame,
    case_study: str,
    *,
    family_col: str = "family",
) -> pl.DataFrame:
    if df.is_empty() or family_col not in df.columns:
        return df

    excluded = excluded_families(case_study)
    if not excluded:
        return df

    return df.filter(~pl.col(family_col).is_in(sorted(excluded)))


def declared_population_members(
    study,
    case_dir: Path,
    names: dict[str, str],
    *,
    produced: dict[str, int],
) -> tuple[dict[str, set[str]], list[str]]:
    # 中文说明
    # 解析每个模型族声明的总体，或报告尚未声明任何总体。
    #
    # 这里会遇到三种状态，而 `OfficialPopulation.one` 对其中两种给出同样的提示语，所以判断应放在这里，不宜简单交给异常处理器。
    #
    # 尚未发布任何总体的登记库并未损坏，可能只是测试夹具或读者新克隆的仓库。这时给出说明，下游比较依靠目录的合格性规则。它比有声明总体的保证弱，但仍是可以明确陈述的依据。此时完全不调用解析器，因为早于该机制的数据库模式会抛出 ``sqlite3.OperationalError: no such table``，要兼容这种状态就不能进入该路径。
    #
    # 若登记库已经发布过总体，却无法解析本次名称，说明其传承关系有缺陷。如果该模型族已有已登记记录，就拒绝：比较这些记录会报告一个没有对应声明的模型族。若该族还没产生任何结果，只需给出说明，因为目前没有任何未被声明涵盖的成员。
    #
    # 使用*实际*总体名称的笔记本，在 CI 测试夹具中不会找到同名总体。预置登记库必须按 ``{cs}-fixture-{family}-validation-v1`` 前缀发布，因为 ``OfficialPopulation.create`` 会匹配成员列表。如果建模笔记本试图以夹具已冻结的名称发布新拟合的哈希，就会被拒绝。应在 ``tests/overrides.yaml`` 中让笔记本的总体名称参数指向夹具名称。笔记本声明的名称代表生产环境中的真实意图，发生变化的是夹具。
    #
    # 返回各模型族解析到的成员，以及要打印的说明。
    """Resolve each family's declared population, or report that none is declared.

    Three states reach this, and `OfficialPopulation.one` reports two of them in the same
    words, which is why the decision lives here rather than in an exception handler.

    A registry that has published no population is not broken - a fixture, or a reader's clean
    clone. It is answered with a note, and the comparison downstream rests on catalog
    admissibility, which is a weaker claim than a declared population but a statable one. The
    resolver is not asked at all: on a registry whose schema predates the mechanism it raises
    ``sqlite3.OperationalError: no such table``, so tolerating that state means not entering it.

    A registry that has published populations and cannot resolve this name has a broken
    lineage. That refuses when the family has registered rows, because comparing them would
    report a family no declaration covers; where the family produced nothing it is only a note,
    since there is nothing yet to be undeclared.

    A notebook naming its *real* populations will not find them in a CI fixture. The seeded
    registries publish under a ``{cs}-fixture-{family}-validation-v1`` prefix, which they have
    to: ``OfficialPopulation.create`` matches on the member list, so a modelling notebook
    publishing its own newly-fitted hashes under a name the fixture had frozen is refused. Point
    the notebook's population-name parameters at the fixture names in ``tests/overrides.yaml``
    rather than working around it here - the name a notebook declares is the one it means in
    production, and the fixture is the thing that differs.

    Returns the resolved members per family and the notes to print.
    """
    from case_studies.research import OfficialPopulation, published_population_names_at

    published = published_population_names_at(case_dir)
    if not published:
        return {}, [
            f"{case_dir} publishes no official populations, so nothing is checked against a "
            "declaration: every comparison rests on catalog admissibility alone."
        ]

    members: dict[str, set[str]] = {}
    notes: list[str] = []
    for family, name in names.items():
        try:
            members[family] = set(OfficialPopulation.one(study, name=name).members)
        except (ValueError, FileNotFoundError) as error:
            if produced.get(family):
                msg = (
                    f"{family} has {produced[family]} registered prediction sets but its "
                    f"declared population {name} does not resolve ({error}). This registry "
                    f"publishes {len(published)} population name(s), so the declaration is "
                    "missing rather than unused. Comparing them would report a family no "
                    "declaration covers. Republish the population, or name the one in force."
                )
                raise RuntimeError(msg) from error
            notes.append(f"no current official population for {family} ({name}): {error}")
    return members, notes


_STRATEGY_ANALYSIS_TABLES = ("backtest_runs", "cohort_metrics", "backtest_paired_metrics")


def strategy_input_counts(case_dir: Path) -> dict[str, int]:
    # 中文说明
    # 返回策略分析笔记本所读三张表的行数。
    #
    # 回测阶段将运行登记到 ``backtest_runs``。``cohort_metrics`` 和 ``backtest_paired_metrics`` 是从这些运行*派生*的。直到不久前，只有 ``cme_futures/17`` 会在自己的案例内派生它们；其他案例之所以有这两张表，仅仅是因为执行过 ``20_strategy_synthesis/01_aggregate_synthesis.py``。这使案例反过来依赖汇总它们的上层章节。
    #
    # 调用方需要区分“没有运行可分析”和“有运行但尚未派生统计结果”。第一种应拒绝，因为下游所有图表和判定都来自回测运行；没有登记时，笔记本得到的是貌似分析已完成的空答案。第二种还有工作待做，且已有两个生成函数都可以在单个案例范围内运行。
    #
    # 缺少登记库或缺少表按零计，这也是新克隆仓库的正常状态。只报告、不抛异常，由调用方决定如何解释。
    """Row counts for the three tables a strategy-analysis notebook reads.

    ``backtest_runs`` is what the backtesting stages register. ``cohort_metrics`` and
    ``backtest_paired_metrics`` are *derived* from those runs, and until recently only
    ``cme_futures/17`` derived them inside its own case study - everywhere else they existed
    solely because ``20_strategy_synthesis/01_aggregate_synthesis.py`` had been run, which makes
    a case study depend upward on the chapter that aggregates it.

    The distinction the caller needs is between "no runs to analyse" and "runs exist but nothing
    has derived from them". The first is a refusal: every figure and gate downstream is computed
    from backtest runs, so with none registered the notebook does not produce a weaker answer,
    it produces an empty one that reads like a finished analysis. The second is work to do, and
    both producers are already case-study-scoped functions.

    A missing registry or a missing table counts as zero, which is the ordinary state of a clean
    clone, and is reported rather than raised so the caller decides what it means.
    """
    import sqlite3

    db_path = Path(case_dir) / "run_log" / "registry.db"
    if not db_path.is_file():
        return dict.fromkeys(_STRATEGY_ANALYSIS_TABLES, 0)
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        present = {
            row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for table in _STRATEGY_ANALYSIS_TABLES:
            counts[table] = (
                db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] if table in present else 0
            )
    return counts


_DERIVED_TABLE_REFERENCES: dict[str, tuple[str, ...]] = {
    "cohort_metrics": ("leader_hash",),
    "backtest_paired_metrics": ("challenger_hash", "benchmark_hash"),
}


def derived_tables_off_canonical_universe(case_dir: Path, universe_filter: str | None) -> set[str]:
    # 中文说明
    # 找出包含按其他资产范围选出记录的派生表。
    #
    # 行数只能回答“表里有没有数据”，重跑真正需要判断的是内容是否仍然适用。``cohort_metrics`` 和 ``backtest_paired_metrics`` 的内容都依据一次*筛选*写入。若早前运行采用不同筛选，该表可能数据齐全却完全不适用。两张表都没有记录是哪次选择生成了它，只能从记录指向的对象反推：每条被引用的 ``backtest_runs`` 记录都会在 ``spec_json`` 中保存资产范围；标准表不能引用标准范围之外的运行。
    #
    # 只评判确实指向 ``backtest_runs`` 行的哈希。``backtest_paired_metrics`` 的 ``benchmark_hash`` 没有外键约束，其等权一侧用的是合成标识 ``side_ew:<cs>:<label>``，有意不对应实际运行。不指向任何运行的标识不能证明存在超出范围的运行；若把缺失哈希解释为 ``"full"``，每次运行都会将配对表永久误报为陈旧。
    #
    # ``cohort_metrics`` 只记录 ``leader_hash``。因此，若一组的领先者在标准范围内，但成员选自更宽的资产池，检查仍会显示正常。该组的试验数、DSR 与 PBO 实际都按更宽的成员集合计算，而 ``k_variants`` 统计的是有可用收益序列的成员数，不是入选成员数，不能代替缺失的筛选标识。要弥补这一缺口，必须把所用筛选记录在行上。
    #
    # 返回需重建的表名。如果案例未锁定资产范围，传入 ``None`` 即返回空集，因为没有可供判断越界的标准范围。
    """Derived tables holding rows that were selected under a different universe.

    A row count answers "has this been populated", which is not the question a rerun needs.
    ``cohort_metrics`` and ``backtest_paired_metrics`` are written from a *selection*, and a
    table populated by an earlier run that made a different selection is fully populated and
    wrong. Nothing in either table records which selection produced it, so it is recovered
    from what the rows point at: every referenced ``backtest_runs`` row carries its universe in
    ``spec_json``, and a canonical table cannot reference a run outside the canonical universe.

    Only hashes that name a ``backtest_runs`` row are judged. ``backtest_paired_metrics``
    carries no FK on ``benchmark_hash`` and its equal-weight side is a synthetic
    ``side_ew:<cs>:<label>`` identifier that is deliberately not a run; an identifier that
    names no run cannot be evidence of a run outside the universe. Treating an absent hash as
    ``"full"`` instead would report the paired table stale on every run forever.

    ``cohort_metrics`` records only ``leader_hash``, so a cohort whose leader is canonical but
    whose membership was drawn from a wider universe reads as clean here. Its trial counts,
    DSR and PBO are computed over that wider membership, and ``k_variants`` counts the members
    that had usable return series rather than the members selected, so it cannot stand in for
    the missing selection identity. Closing that gap needs the selection persisted on the row.

    Returns the table names to rebuild. An unpinned case study passes ``None`` and gets the
    empty set, because there is no canonical universe for a row to be outside of.
    """
    if universe_filter is None:
        return set()

    from case_studies.utils.backtest_explorer import _parse_spec
    from case_studies.utils.backtest_presets import strategy_view

    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return set()

    stale: set[str] = set()
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        present = {
            row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "backtest_runs" not in present:
            return set()
        universes = {
            row[0]: (
                strategy_view(_parse_spec(row[1]) or {}).get("signal", {}).get("universe_filter")
                or "full"
            )
            for row in db.execute("SELECT backtest_hash, spec_json FROM backtest_runs")
        }
        for table, columns in _DERIVED_TABLE_REFERENCES.items():
            if table not in present:
                continue
            for column in columns:
                referenced = [
                    row[0]
                    for row in db.execute(f"SELECT {column} FROM {table}")  # noqa: S608
                    if row[0] is not None
                ]
                if any(universes[h] != universe_filter for h in referenced if h in universes):
                    stale.add(table)
    return stale
