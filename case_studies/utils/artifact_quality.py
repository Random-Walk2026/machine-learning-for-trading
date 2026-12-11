# 中文说明
# 统计某个生产阶段刚写出的数据，检查其分布和覆盖情况。
#
# 在生成产物的 notebook 末尾，针对即将写出的数据帧，
# 需要问三个问题：
#
# 1. **数据量是否符合预期？** 仅问“已有行是否都非空”还不够。如果预期有一百万行，
#    某个阶段却只输出一千行，即使报告没有缺失值，结果也有问题。
#    ``coverage_against`` 将实际生成的键与调用方声明的全集进行比较。
# 2. **各列有哪些值？** ``profile_columns`` 为每列给出一行统计量，包括空值数、
#    零值数、非有限值数、不同值的个数、分位数和尾部比率。
# 3. **有哪些异常之处？** ``flag_columns`` 标记统计表中超过阈值的行，
#    并注明原因。
#
# 这里的检查都不会抛出异常。零值占比为 0.5 对收益率来说是缺陷，对二元方向标签来说却是正常的。
# 空值占比为 45% 对价格来说是缺陷，对需要两个到期日才能计算的期限结构特征来说则符合预期。
# 只有 notebook 作者知道具体属于哪种情况，因此，这里列出实际数值，
# 由作者用文字说明并确认。*确实会*拒绝放行的检查位于
# ``coverage.py`` 和 ``notebook_contracts.py``。
#
# 输入和输出都使用 Polars。只有当调用方进入可视化环节时才使用 Pandas。
"""Descriptive statistics and coverage for what a production stage just wrote.

Three questions, asked at the end of the notebook that produces an artifact, about
the frame it is about to write:

1. **Is it the size it should be?** Not "are the rows it has non-null" - a stage that
   emits a thousand rows where a million were expected reports no missing values and
   is wrong. ``coverage_against`` compares the produced keys to the universe the
   caller declares.
2. **What is in each column?** ``profile_columns`` gives one row per column: nulls,
   zeros, non-finites, distinct count, quantiles and a tail ratio.
3. **What is unusual?** ``flag_columns`` marks the profile rows that cross a
   threshold, with the reason attached.

Nothing here raises. A zero share of 0.5 is a defect in a return and correct in a
binary direction label; a 45% null share is a defect in a price and expected in a
term-structure feature that needs two expiries. Only the notebook author knows
which, so this surfaces the number and the author signs off on it in prose. The
gates that *do* refuse live in ``coverage.py`` and ``notebook_contracts.py``.

Polars in, polars out. Pandas only if a caller is at a visualization boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

__all__ = [
    "coverage_against",
    "cross_sectional_dispersion",
    "explain_missing",
    "flag_columns",
    "label_universe",
    "profile_columns",
    "quality_report",
    "render_cross_sectional_dispersion",
    "render_quality_report",
]

# : 每个数值列都报告这些分位数。最外侧的一对分位数能揭示
# : 厚尾，中间的三个分位数则刻画分布主体的形状。
DEFAULT_QUANTILES: tuple[float, ...] = (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999)

# : 供参考的阈值。阈值有意设得较宽，只用于提示读者要检查哪些地方，
# : 不用来判定结果是否可接受。可为各个 notebook 传入更严格的阈值。
DEFAULT_RULES: dict[str, float] = {
    "null_share": 0.20,
    "zero_share": 0.60,
    "tail_ratio": 25.0,
}


def _numeric_columns(frame: pl.DataFrame, exclude: Sequence[str]) -> list[str]:
    excluded = set(exclude)
    return [c for c, dtype in frame.schema.items() if dtype.is_numeric() and c not in excluded]


def profile_columns(
    frame: pl.DataFrame,
    *,
    key_columns: Sequence[str] = (),
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pl.DataFrame:
    # 中文说明
    # 每个数值列对应一行，说明有多少数据，以及分布是什么形状。
    #
    # 统计时排除 ``key_columns``，因为证券标识符或交叉验证折编号的分布没有报告价值。
    # 非有限值和空值分别计数。空值表示缺少观测，无穷值则表示计算观测值时发生了溢出。
    # 两者的成因不同，尽管大多数下游代码对它们的处理方式相同。
    #
    # ``tail_ratio`` 的定义是 ``|q99.9| / |q75|``。这个比率不受尺度影响，
    # 可以看出哪些列的极端值比分布主体大了若干个数量级。分母为零时，结果记为空值，
    # 而非无穷值，这样该列仍可排序。
    """One row per numeric column: how much is there, and what shape is it.

    ``key_columns`` are excluded - a symbol id or a fold index has no distribution
    worth reporting. Non-finite values are counted separately from nulls: a null is
    an absent observation and an infinity is a computed one that overflowed, and the
    two have different causes even though most downstream code treats them alike.

    ``tail_ratio`` is ``|q99.9| / |q75|``, which is a scale-free way to see a column
    whose extreme values are orders of magnitude past its body. It is null where the
    denominator is zero rather than infinite, so the column stays sortable.
    """
    columns = _numeric_columns(frame, key_columns)
    if not columns:
        return pl.DataFrame(schema={"column": pl.String})

    rows: list[dict[str, object]] = []
    height = frame.height
    for name in columns:
        series = frame[name]
        finite = series.drop_nulls()
        n_nonfinite = int(finite.is_infinite().sum() or 0) + int(finite.is_nan().sum() or 0)
        clean = finite.filter(finite.is_finite())
        row: dict[str, object] = {
            "column": name,
            "rows": height,
            "n_null": int(series.null_count()),
            "null_share": series.null_count() / height if height else None,
            "n_nonfinite": n_nonfinite,
            "n_zero": int((clean == 0).sum() or 0),
            "zero_share": (float((clean == 0).sum() or 0) / clean.len()) if clean.len() else None,
            "n_distinct": int(clean.n_unique()),
            "constant": clean.n_unique() <= 1 if clean.len() else None,
            "mean": float(clean.mean()) if clean.len() else None,
            "std": float(clean.std()) if clean.len() > 1 else None,
        }
        for q in quantiles:
            row[f"q{q:g}"] = float(clean.quantile(q)) if clean.len() else None
        body = row.get("q0.75")
        tail = row.get("q0.999")
        row["tail_ratio"] = (
            abs(tail) / abs(body) if body not in (None, 0) and tail is not None else None
        )
        rows.append(row)
    return pl.DataFrame(rows)


def coverage_against(
    produced: pl.DataFrame,
    expected: pl.DataFrame,
    *,
    keys: Sequence[str],
) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 该阶段的实际输出覆盖了所声明全集中的多少键。
    #
    # ``expected`` 是调用方声明的键全集，该阶段应为其中每个键生成一行。例如，
    # 它可以是仅含某一折验证窗口的标签数据、交易日历与证券全集的笛卡尔积，
    # 或供模型打分的特征面板。比较前，两个数据帧都只保留去重后的 ``keys``，
    # 因此传入的数据帧可以包含额外的列。
    #
    # 返回的 ``summary`` 给出各项计数，``missing`` 和 ``unexpected`` 则分别列出
    # 缺失和预期之外的键元组。借助这些元组才能解读计数：少数证券完全缺失，
    # 与所有证券都缺少最初几周的数据，可以得到相同的百分比，但前者是证券范围受限，
    # 后者是预热期所致。按实体列对 ``missing`` 分组即可区分这两种情况。
    """How much of the declared universe the stage actually produced.

    ``expected`` is the universe the caller declares this stage owes a row for - the
    label artifact restricted to a fold's validation window, a trading calendar
    crossed with the symbol universe, the feature panel a model is scored on. Both
    frames are reduced to their distinct ``keys`` before comparison, so passing a
    frame with extra columns is fine.

    Returns ``summary`` with the counts, plus ``missing`` and ``unexpected`` carrying
    the key tuples themselves. The tuples are what make the number readable: a
    handful of symbols absent entirely and every symbol missing its first weeks give
    the same percentage and are a universe restriction and a warm-up respectively.
    Group ``missing`` by the entity column to tell them apart.
    """
    key_list = list(keys)
    mismatched = [
        (k, expected.schema[k], produced.schema[k])
        for k in key_list
        if expected.schema[k] != produced.schema[k]
    ]
    if mismatched:
        detail = "; ".join(
            f"{k}: expected {want} but produced {got}" for k, want, got in mismatched
        )
        raise ValueError(
            "key dtypes differ between the produced frame and the declared universe, so "
            f"every row would read as missing - {detail}. Cast explicitly in the notebook: "
            "a silent cast here is how a Date label artifact and a Datetime prediction set "
            "come to report full coverage of nothing."
        )
    got = produced.select(key_list).unique()
    want = expected.select(key_list).unique()
    missing = want.join(got, on=key_list, how="anti")
    unexpected = got.join(want, on=key_list, how="anti")
    summary = pl.DataFrame(
        [
            {
                "expected": want.height,
                "produced": got.height,
                "missing": missing.height,
                "unexpected": unexpected.height,
                "coverage": (want.height - missing.height) / want.height if want.height else None,
            }
        ]
    )
    return {"summary": summary, "missing": missing, "unexpected": unexpected}


def flag_columns(
    profile: pl.DataFrame,
    *,
    rules: dict[str, float] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 列出读者需要检查的统计表行，并注明原因。
    #
    # 标记提示作者用一句话说明原因，并不表示检查失败。每条规则为 ``profile`` 中的一项统计量
    # 设定上限。没有超过任何上限的数据列不会出现在结果中。非有限值和常量列总会被标记，
    # 因为即使它们有合理的原因，也需要明确说明。
    """The profile rows a reader should look at, with the reason attached.

    A flag is a request for a sentence of explanation, not a failure. Every rule is a
    ceiling on a column of ``profile``; a column crossing none of them is absent from
    the result. Non-finite values and constants are always flagged, because neither
    has a legitimate reading that does not need saying out loud.
    """
    active = DEFAULT_RULES | (rules or {})
    reasons: list[pl.Expr] = [
        pl.when(pl.col("n_nonfinite") > 0)
        .then(pl.format("{} non-finite values", pl.col("n_nonfinite")))
        .otherwise(None),
        pl.when(pl.col("constant")).then(pl.lit("constant over every row")).otherwise(None),
    ]
    for column, ceiling in active.items():
        if column not in profile.columns:
            continue
        reasons.append(
            pl.when(pl.col(column) > ceiling)
            .then(pl.format(f"{column} {{}} above {ceiling:g}", pl.col(column).round(4)))
            .otherwise(None)
        )
    flagged = profile.with_columns(pl.concat_list(reasons).list.drop_nulls().alias("flags")).filter(
        pl.col("flags").list.len() > 0
    )
    return flagged.select(
        "column", pl.col("flags").list.join("; ").alias("why"), pl.exclude("column", "flags")
    )


def quality_report(
    frame: pl.DataFrame,
    *,
    name: str,
    key_columns: Sequence[str] = (),
    expected: pl.DataFrame | None = None,
    keys: Sequence[str] | None = None,
    rules: dict[str, float] | None = None,
    entity: str | Sequence[str] | None = None,
    session: str | None = None,
    expected_missing: dict[str, MissingExpectation] | None = None,
) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 给出各列的描述统计、标记和覆盖情况，并在已声明缺口成因时给出解释。
    #
    # ``entity`` 和 ``session`` 指定键的两个维度。如果需要多个字段才能标识实体，
    # 就给 ``entity`` 传入一个序列，例如用标的资产和金融工具标识期权合约，
    # 或用品种和曲线上的位置标识期货曲线。给出这两个维度后，``explain_missing``
    # 会对缺失键分类，``expected_missing`` 则声明各个位置的缺失可由哪种机制解释。
    # 这样，报告就能区分设计使然的缺口和缺陷造成的缺口。若未给出这两个维度，
    # 报告仍会列出覆盖情况的计数，但 notebook 只能断言某个百分比可以接受，
    # 却说不清它是怎么来的。
    #
    # 函数直接返回数据帧，不打印结果，由 notebook 决定如何展示各表，
    # 并据此写出验收说明。
    """Profile, flags, coverage and (when the shortfall is declared) its explanation.

    ``entity`` and ``session`` name the two axes of the key; ``entity`` takes a sequence where
    the entity is compound, as it is for an option contract keyed by underlying and instrument or
    a futures curve keyed by product and position. Given them, the missing
    keys are classified by ``explain_missing`` and ``expected_missing`` declares which
    positions a mechanism accounts for, so the report distinguishes a shortfall that is
    the design from one that is a defect. Without them the report still carries the
    coverage counts, and the notebook is left asserting a percentage is acceptable
    without saying what produced it.

    Returns the frames rather than printing them, so the notebook decides how to
    display each and writes its own sign-off around them.
    """
    profile = profile_columns(frame, key_columns=key_columns)
    report: dict[str, pl.DataFrame] = {
        "profile": profile,
        "flags": flag_columns(profile, rules=rules),
    }
    if expected is not None:
        coverage = coverage_against(frame, expected, keys=keys or list(key_columns))
        report.update({f"coverage_{part}": value for part, value in coverage.items()})
        if entity is not None and session is not None and coverage["missing"].height:
            explanation = explain_missing(
                coverage["missing"],
                frame,
                entity=entity,
                session=session,
                expected=expected_missing,
            )
            report.update({f"missing_{part}": value for part, value in explanation.items()})
    report["name"] = name
    return report


def cross_sectional_dispersion(
    frame: pl.DataFrame,
    *,
    value: str,
    entity: str = "symbol",
    session: str = "timestamp",
    eps: float | None = None,
) -> dict:
    # 中文说明
    # 在每个决策时点，这组预测能给不同实体排出先后吗？
    #
    # ``profile_columns`` 无法回答这个问题。它的 ``constant`` 标记取决于整列是否满足
    # ``n_unique() <= 1``，因此，即使每个时间戳内所有预测值都相同，只要这个值
    # 随时间缓慢变化，整列统计仍会显示预测值有变化。恰恰是这样的预测无法给实体排序：
    # 据此构建的 top-k 组合只在最初建仓，此后从不更换持仓，交易次数在零到两次之间，
    # 几乎不产生交易成本，甚至可能单凭不交易就在由成本主导的排行榜上居首。
    #
    # 因此，必须在每个 ``session`` **内部**衡量不同 ``entity`` 之间的离散程度，
    # 并检验标准差是否小于或等于 ``eps``。这一个条件就能涵盖两种情形：截面上的值完全相同时，
    # 标准差为零；正则化拟合若只留下浮点噪声，没有得到严格的常数，标准差也极小。
    # 在全部九个注册表的 24 行非正规数记录上，测得的标准差为 1.95e-17 至 2.02e-17，
    # 而真正存在截面差异时，最小值为 1.69e-03。
    #
    # 最初还并列写了一个 ``n_distinct == 1`` 条件，后来将其删除了。
    # 变异测试表明它不起作用，因为它能检出的每个截面，标准差条件都已经能检出。
    # 报告仍列出 ``n_distinct``，以便读者判断被标记的时段属于上述哪种情形。
    #
    # ``eps`` 默认使用注册表退化判定规则所用的常量。直接导入这个常量可避免重复定义导致取值不一致。
    # 这里采用延迟导入，因为阶段 02 的 notebook 会加载本模块，而本模块在模块级有意只依赖 Polars。
    #
    # 返回 ``per_session`` 和 ``summary``，其中前者每个决策时点对应一行。
    # 与本模块的其他检查一样，**此检查不会抛出异常**。如果预测在 500 个时间戳中有 3 个
    # 无法排出先后，可能是缺陷，也可能恰逢三个假日，只有 notebook 作者知道具体原因。
    # 会拒绝放行的检查位于 ``notebook_contracts.degenerate_prediction_sql``。
    """Does this forecast order anything at each decision time?

    ``profile_columns`` cannot answer that. Its ``constant`` flag is
    ``n_unique() <= 1`` over the whole column, so a forecast that is constant
    within every timestamp and merely drifts across them profiles as varied. That
    is the exact shape that ranks nothing: a top-k book built from it fills once and
    never replaces, trades between zero and two times, pays almost no cost, and can
    top a cost-dominated leaderboard on the strength of not trading.

    So the dispersion has to be measured **within** ``session``, across ``entity``,
    and the test is a standard deviation at or below ``eps``. That covers both shapes
    with one clause: an exactly-constant cross-section has a standard deviation of
    zero, and a regularized fit that leaves float noise instead of a constant carries
    1.95e-17 to 2.02e-17 - measured on the 24 denormal rows across all nine
    registries, against a smallest genuine value of 1.69e-03.

    An ``n_distinct == 1`` clause was written beside it first and removed: mutation
    showed it dead, because every cross-section it catches the standard deviation
    already catches. ``n_distinct`` is still reported, because a reader looking at a
    flagged session wants to know which of the two shapes it is.

    ``eps`` defaults to the same constant the registry's degeneracy rule uses, imported
    rather than restated so the two cannot drift apart. The import is deferred because
    this module is loaded by stage-02 notebooks and deliberately depends on nothing but
    polars at module level.

    Returns ``per_session``, one row per decision time, and ``summary``. **It does not
    raise**, in keeping with the rest of this module: a prediction set that ranks
    nothing at 3 of 500 timestamps may be a defect or may be three holidays, and only
    the notebook author knows which. The gate that refuses lives in
    ``notebook_contracts.degenerate_prediction_sql``.
    """
    if eps is None:
        from case_studies.utils.notebook_contracts import _DEGENERATE_IC_EPS

        eps = _DEGENERATE_IC_EPS

    missing = [c for c in (value, entity, session) if c not in frame.schema]
    if missing:
        raise KeyError(f"frame has no column(s) {missing}; it carries {sorted(frame.schema)}")

    per_session = (
        frame.select(session, entity, value)
        .drop_nulls(value)
        .group_by(session)
        .agg(
            n_entities=pl.len(),
            n_distinct=pl.col(value).n_unique(),
            std=pl.col(value).std(),
            spread=pl.col(value).max() - pl.col(value).min(),
        )
        .with_columns(
            # 一个时段如果只有一个实体，就没有可供排序的对象，谈不上排序失败。
            # 若将这样的时段标记为退化，就会把证券范围缩减到仅剩一只证券
            # 误报为模型缺陷。
            degenerate=(pl.col("n_entities") > 1) & (pl.col("std").fill_null(0.0) <= eps),
        )
        .sort(session)
    )

    rankable = per_session.filter(pl.col("n_entities") > 1)
    n_degenerate = int(per_session.get_column("degenerate").sum())
    summary = {
        "value": value,
        "n_sessions": per_session.height,
        "n_rankable_sessions": rankable.height,
        "n_degenerate": n_degenerate,
        "share_degenerate": (n_degenerate / rankable.height) if rankable.height else None,
        "min_std": float(rankable.get_column("std").min()) if rankable.height else None,
        "median_std": float(rankable.get_column("std").median()) if rankable.height else None,
        "eps": eps,
    }
    return {"per_session": per_session, "summary": summary}


# : 这些渲染函数打印数据帧时统一使用的表宽。Polars 默认宽度为 80 个字符，
# : 会把一张 19 列的统计表折成许多难以阅读的片段。这张表本应让人一眼看清，
# : 宽度为 80 时却做不到。notebook 的输出区足以容纳更宽的表。
WIDE = 240


def render_quality_report(report: dict, *, max_rows: int = 80) -> None:
    # 中文说明
    # 按 notebook 读者的阅读顺序打印 ``quality_report``，先看覆盖缺口。
    #
    # 先列覆盖情况，因为其他表无法回答这个问题：即使每列的统计结果都没有异常，
    # 如果数据帧只覆盖全集的十分之一，结果仍然有问题。如果缺口已经分类，就在旁边打印原因，
    # 并单独列出尚待解释的数量。“覆盖率为 76%”与“覆盖率为 76%，缺口全部来自已声明的
    # 252 个交易时段的估计预热期，没有无法解释的缺失”，百分比相同，结论却不同。
    # 随后列出被标记的列，这是验收说明中必须回应的简短清单。
    # 最后列出完整的描述统计表。
    """Print a ``quality_report`` as a notebook reader should read it: shortfall first.

    Coverage leads because it is the question the other tables cannot answer - a frame
    whose every column profiles cleanly is still wrong if it is a tenth of the universe.
    Where the shortfall has been classified, the explanation prints next to it and the
    residual is stated as its own number, because "76% coverage" and "76% coverage, all
    of it a declared 252-session estimation burn-in, nothing unexplained" are the same
    percentage and different findings. Flags come next as the shortlist a sign-off has
    to speak to, and the full profile last.
    """
    print(f"=== {report['name']} ===")

    summary = report.get("coverage_summary")
    if summary is not None:
        row = summary.row(0, named=True)
        share = "n/a" if row["coverage"] is None else f"{row['coverage']:.2%}"
        # 显示文字：覆盖率 `{share}`：实际生成 `{row['produced']:,}` 个键，声明的键共 `{row['expected']:,}` 个，缺失 `{row['missing']:,}` 个，预期之外 `{row['unexpected']:,}` 个
        print(
            f"coverage {share}: {row['produced']:,} of {row['expected']:,} declared keys, "
            f"{row['missing']:,} missing, {row['unexpected']:,} unexpected"
        )
        explained = report.get("missing_summary")
        if explained is not None and explained.height:
            # 显示文字：缺失键所在的位置及缺失原因：
            print("where the missing keys sit, and what accounts for them:")
            with pl.Config(
                tbl_rows=8,
                tbl_cols=9,
                fmt_str_lengths=40,
                tbl_width_chars=WIDE,
                tbl_hide_dataframe_shape=True,
            ):
                print(explained)
            undeclared = int(explained.filter(pl.col("why") == "not declared")["n_keys"].sum() or 0)
            excess = int(explained["excess_keys"].sum() or 0)
            over = int(explained["entities_over"].sum() or 0)
            # 显示文字：待解释的缺口：`{undeclared:,}` 个键所在的位置未声明缺失机制，另有 `{excess:,}` 个键超出声明的限额，涉及 `{over}` 个实体
            print(
                f"residual to explain: {undeclared:,} key(s) in positions no mechanism was "
                f"declared for, and {excess:,} spent past a declared budget by {over} entities"
            )
        else:
            missing = report.get("coverage_missing")
            if missing is not None and missing.height:
                # 要检查键的每个维度，不能只看第一维。缺口集中在少数实体上，与整个时间戳的数据缺失，
                # 是两种不同的缺陷：前者是证券范围受限，后者是行情数据中断。
                # 只报告排在第一位的键列，就只能看出其中一种，另一种则会被掩盖。
                for key in missing.columns:
                    per_key = missing.group_by(key).len().sort("len", descending=True)
                    # 显示文字：有 `{per_key.height}` 个不同的 `{key}` 取值存在缺口，缺失最多的是：
                    print(f"  {per_key.height} distinct {key} values are short; worst:")
                    with pl.Config(tbl_rows=8, tbl_hide_dataframe_shape=True):
                        print(per_key.head(8))

    flags = report["flags"]
    if flags.height == 0:
        # 显示文字：没有任何列超过阈值
        print("no column crossed a threshold")
    else:
        # 显示文字：有 `{flags.height}` 列需要说明：
        print(f"{flags.height} column(s) to speak to:")
        with pl.Config(
            tbl_rows=max_rows,
            tbl_cols=4,
            fmt_str_lengths=110,
            tbl_width_chars=WIDE,
            tbl_hide_dataframe_shape=True,
        ):
            print(flags.select("column", "why", "rows", "n_null"))

    with pl.Config(
        tbl_rows=max_rows, tbl_cols=20, tbl_width_chars=WIDE, tbl_hide_dataframe_shape=True
    ):
        print(report["profile"])


# : 一项预期缺失声明包括两部分：该机制允许每个实体缺失多少个时段，
# : 以及机制的名称。限额为 ``None`` 表示无需为该机制指定每个实体的缺失上限，
# : 例如某个实体在其整个存续期内都不属于证券全集。
# : 此时，该位置的缺失有明确原因，但数量没有上限。
MissingExpectation = tuple[int | None, str]


def explain_missing(
    missing: pl.DataFrame,
    produced: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    session: str,
    expected: dict[str, MissingExpectation] | None = None,
) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 将缺失键分为两部分：机制能够解释的键，以及尚待解释的其余键。
    #
    # 单凭覆盖率无法作出判断。如果某个阶段的特征需要一年的历史数据才能计算，
    # 那么对五年样本来说，最初的五分之一无需生成任何行，覆盖率达到 80% 就已完整。
    # 如果同样比例的缺失分散在每只证券报价区间的中段，那么即使覆盖率相同，该阶段也出了问题。
    # 要区分这两种情况，需看缺失键相对于该实体实际生成的行处在*什么位置*。
    # 本函数据此分类：
    #
    # ``leading``
    #     位于该实体实际生成的首行之前。原因可能是回看期、预热期、估计窗口，
    #     或者上市日期晚于样本起始日期。
    # ``trailing``
    #     位于该实体实际生成的末行之后。原因可能是前瞻标签的时间跨度超出样本末尾，
    #     或者证券已经退市。
    # ``interior``
    #     位于该实体实际生成数据的区间内部，缺口前后都有数据行。
    #     任何窗口长度都无法解释这种缺口。
    # ``absent``
    #     该实体没有生成任何行。这意味着证券范围受限，也是百分比最容易误导人的情形：
    #     部分实体完全没有覆盖，看起来却像是所有实体的覆盖都不够充分。
    #
    # ``expected`` 声明每种位置的缺失机制，以及该机制允许每个实体缺失多少个时段，
    # 例如 ``{"trailing": (10, "10-session forward label horizon")}``。如果某个位置没有对应条目，该位置的缺失就全部有待解释。
    # 如果某个实体在某个位置的缺失数超过限额，该实体在该位置的缺失键都会列入 ``residual``，
    # 超额数量则计入汇总。验收说明需要回应的正是这部分缺口，其余缺失按声明均属设计预期。
    """Split the missing keys into the ones a mechanism accounts for and the residual.

    A coverage percentage on its own decides nothing. A stage whose features need a
    year of history before they resolve, against a five-year sample, owes no row for
    the first fifth of it and is complete at 80%; a stage losing the same fraction
    scattered through the middle of every symbol's quoted range is broken at the same
    number. The two are told apart by *where* the key sits relative to what the entity
    did produce, so that is what this classifies:

    ``leading``
        Before the entity's first produced row. A lookback, a burn-in, an estimation
        window, or a listing date later than the sample start.
    ``trailing``
        After its last produced row. A forward label's horizon running off the end of
        the sample, or a delisting.
    ``interior``
        Inside the entity's own produced span, with rows on both sides. No window
        length explains one of these.
    ``absent``
        The entity produced no row at all. A universe restriction, and the case a
        percentage misleads on hardest: it reads as thin coverage of everything rather
        than no coverage of some.

    ``expected`` declares the mechanism per position and the sessions per entity it may
    cost: ``{"trailing": (10, "10-session forward label horizon")}``. A position with no
    entry is unexplained in full. An entity spending more than its budget contributes
    its keys to ``residual`` and its excess to the summary, and that is what a sign-off
    speaks to - the rest is design, which is what declaring it says.
    """
    entity_cols = [entity] if isinstance(entity, str) else list(entity)
    span = produced.group_by(entity_cols).agg(
        pl.col(session).min().alias("_first"),
        pl.col(session).max().alias("_last"),
    )
    classified = (
        missing.join(span, on=entity_cols, how="left")
        .with_columns(
            pl.when(pl.col("_first").is_null())
            .then(pl.lit("absent"))
            .when(pl.col(session) < pl.col("_first"))
            .then(pl.lit("leading"))
            .when(pl.col(session) > pl.col("_last"))
            .then(pl.lit("trailing"))
            .otherwise(pl.lit("interior"))
            .alias("where")
        )
        .drop("_first", "_last")
    )

    declared = expected or {}
    per_entity = classified.group_by([*entity_cols, "where"]).len().rename({"len": "sessions"})
    rows: list[dict[str, object]] = []
    residual_frames: list[pl.DataFrame] = []
    for position in ("absent", "leading", "interior", "trailing"):
        part = per_entity.filter(pl.col("where") == position)
        if part.height == 0:
            continue
        budget, why = declared.get(position, (0, "not declared"))
        over = part.filter(pl.col("sessions") > budget) if budget is not None else part.head(0)
        excess = int((over["sessions"] - budget).sum()) if budget is not None and over.height else 0
        rows.append(
            {
                "where": position,
                "n_keys": int(part["sessions"].sum()),
                "n_entities": part.height,
                "sessions_p50": float(part["sessions"].median()),
                "sessions_max": int(part["sessions"].max()),
                "budget": budget,
                "entities_over": over.height,
                "excess_keys": excess,
                "why": why,
            }
        )
        if over.height:
            residual_frames.append(
                classified.filter(pl.col("where") == position).join(
                    over.select(entity_cols), on=entity_cols, how="semi"
                )
            )

    residual = pl.concat(residual_frames) if residual_frames else classified.head(0)
    return {
        "classified": classified,
        "per_entity": per_entity,
        "summary": pl.DataFrame(rows) if rows else pl.DataFrame(schema={"where": pl.String}),
        "residual": residual,
    }


def label_universe(
    case_dir: Path | str,
    *,
    labels: Sequence[str] | None = None,
    keys: Sequence[str] = ("symbol", "timestamp"),
) -> pl.DataFrame:
    # 中文说明
    # 将案例研究标签所声明的键去重，以 ``expected`` 数据帧的形式返回。
    #
    # 特征生成阶段应为每个这样的键提供一行数据。如果某个键只有标签，没有对应的特征行，
    # 就没有模型能为它打分。这里直接读取标签，正是因为不能仅凭该阶段自身的输入来确定全集：
    # 一个面板可能内部一致、没有空值，却仍缺少标签所声明全集的五分之一。
    #
    # ``labels`` 指定要取并集的产物，默认使用 ``labels/`` 下的所有 Parquet 文件。
    # 无论标签值是否为空，该行都会计入，因为当前阶段并不知道后续阶段会根据哪些标签进行筛选。
    #
    # 本函数和 ``coverage_against`` 都不会强制转换数据类型。如果标签数据将键 ``timestamp``
    # 存为 ``Date``，而特征面板将同一个键存为 ``Datetime``，两者确实存在分歧。
    # 用类型转换掩盖这种分歧，就可能在原始键根本对不上的情况下报告完全覆盖。
    """The distinct keys the case study's labels declare, as an ``expected`` frame.

    This is what a feature stage owes a row for: a key carrying a label and no feature
    row is one no model can be asked to score. Reading it here rather than trusting the
    stage's own inputs is the whole point - a panel can be internally consistent, carry
    no nulls, and still be missing a fifth of the universe the labels declare.

    ``labels`` names the artifacts to union; the default is every parquet in
    ``labels/``. A row is counted whether or not its label value is null, because a
    stage does not know which labels a later stage will filter on.

    No dtype coercion happens here or in ``coverage_against``. A label artifact keying
    ``timestamp`` as ``Date`` against a feature panel keying it as ``Datetime`` is a real
    disagreement, and casting it away is how a frame reports full coverage of nothing.
    """
    directory = Path(case_dir) / "labels"
    paths = (
        [directory / f"{name}.parquet" for name in labels]
        if labels is not None
        else sorted(directory.glob("*.parquet"))
    )
    frames = [
        pl.scan_parquet(path).select(list(keys)).unique().collect()
        for path in paths
        if path.is_file()
    ]
    if not frames:
        raise FileNotFoundError(f"no label artifact under {directory}; the universe is undefined")
    return pl.concat(frames).unique()


def explain_column_gaps(
    frame: pl.DataFrame,
    *,
    columns: Sequence[str],
    entity: str | Sequence[str],
    session: str,
    expected: dict[str, dict[str, MissingExpectation]] | None = None,
) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 确定每列的空值相对于该列实际有值的行处在什么位置。
    #
    # ``coverage_against`` 检查该阶段是否为某个键写出了一行数据。如果每个键都有一行，
    # 只是估计窗口内的特征值留空，那么按这项检查，覆盖情况完全符合要求，但交付的产物中
    # 仍可能有十分之一的面板缺少该特征，因为键都在，缺的是值。本函数逐列检查缺失位置：
    # 该列为空的键构成缺失集合，有值的键构成该列实际产出的集合，
    # 再由 ``explain_missing`` 对缺口进行分类。这样就能区分拟合特征的预热期
    # 与拟合序列中段的缺口。
    #
    # 要让结果可用于判断，就需要逐列声明缺失原因，因为同一产物中不同类别的特征缺失的行并不相同：
    # 滚动模型在预热期内没有结果，全市场序列在其出现之前没有数据，
    # 而相对于报价曲面计算的价差，在曲面没有报价的每个键上都无法计算。
    # 因此，``expected`` 将列名映射到 ``explain_missing`` 所接受的分位置声明。
    # 没有对应声明的列也会纳入统计；由于该列未声明任何缺失原因，其所有空值都计入待解释的缺口。
    """Where each column's nulls sit relative to the rows that column did produce.

    ``coverage_against`` asks whether the stage wrote a row for a key. A stage that
    writes one row per key and leaves the estimation window null answers that question
    perfectly and still ships an artifact whose feature is absent for a tenth of the
    panel, because the key is present and only the value is not. This asks the same
    positional question of each column on its own: the keys where the column is null
    are its missing set, the keys where it carries a value are what it produced, and
    ``explain_missing`` classifies the difference. A fitted feature's burn-in and a hole
    in the middle of a fitted series then read as the two different things they are.

    Declaring per column is what makes the answer usable, because the families in one
    artifact do not lose the same rows: a rolling model owes its burn-in, a
    market-wide series owes everything before the series existed, and a spread against
    a quoted surface owes every key the surface does not quote. ``expected`` therefore
    maps a column name to the per-position declaration ``explain_missing`` takes. A
    column with no entry is still measured; nothing is declared for it, so all of its
    nulls land in the residual.
    """
    entity_cols = [entity] if isinstance(entity, str) else list(entity)
    key_cols = [*entity_cols, session]
    declared = expected or {}
    summaries: list[pl.DataFrame] = []
    residuals: list[pl.DataFrame] = []
    per_column: list[dict[str, object]] = []
    for column in columns:
        produced = frame.filter(pl.col(column).is_not_null()).select(key_cols)
        missing = frame.filter(pl.col(column).is_null()).select(key_cols)
        per_column.append(
            {
                "column": column,
                "rows": frame.height,
                "n_null": missing.height,
                "coverage": (frame.height - missing.height) / frame.height
                if frame.height
                else None,
                "declared": column in declared,
            }
        )
        if missing.height == 0:
            continue
        parts = explain_missing(
            missing,
            produced,
            entity=entity_cols,
            session=session,
            expected=declared.get(column),
        )
        summaries.append(parts["summary"].with_columns(pl.lit(column).alias("column")))
        if parts["residual"].height:
            # explain_missing 已将未声明位置的缺失键计入此处：该位置的限额默认为零，
            # 因此凡是在该位置有缺失的实体都超过了限额，其缺失键都会计入待解释的缺口。
            # 若再添加一次，每个未解释的空值就会被计算两遍。
            residuals.append(parts["residual"].with_columns(pl.lit(column).alias("column")))

    summary = (
        pl.concat(summaries).select("column", pl.exclude("column"))
        if summaries
        else pl.DataFrame(schema={"column": pl.String, "where": pl.String})
    )
    residual = (
        pl.concat(residuals, how="diagonal_relaxed")
        if residuals
        else pl.DataFrame(schema={"column": pl.String})
    )
    return {
        "per_column": pl.DataFrame(per_column),
        "summary": summary,
        "residual": residual,
    }


def render_column_gaps(gaps: dict[str, pl.DataFrame], *, max_rows: int = 60) -> None:
    # 中文说明
    # 按验收时的阅读顺序打印 ``explain_column_gaps`` 的结果。
    #
    # 先看各列的覆盖率，因为覆盖率为 100% 的列无需再看，而覆盖率为 55% 的列正是要追查的对象。
    # 接着按位置列出有缺失的各列的明细。最后用一个数字列出尚待解释的缺失总数，
    # 让验收说明具体回应所有声明都无法解释的缺口，而不止是评述一个百分比。
    """Print ``explain_column_gaps`` the way a sign-off has to read it.

    Per-column coverage first, because a column at 100% needs no further reading and a
    column at 55% is the whole question. The positional breakdown second, for the
    columns that lost anything. The residual last as a single number, so the sign-off
    speaks to what no declaration accounts for rather than to a percentage.
    """
    per_column = gaps["per_column"]
    dense = per_column.filter(pl.col("n_null") == 0)
    # 显示文字：共 `{per_column.height}` 个特征列，其中 `{dense.height}` 列在每个键上都有值
    print(f"{per_column.height} feature column(s), {dense.height} with a value at every key")
    with pl.Config(
        tbl_rows=max_rows, tbl_cols=5, tbl_width_chars=WIDE, tbl_hide_dataframe_shape=True
    ):
        print(per_column.filter(pl.col("n_null") > 0).sort("coverage"))

    summary = gaps["summary"]
    if summary.height:
        # 显示文字：各列空值所在的位置及缺失原因：
        print("where each column's nulls sit, and what accounts for them:")
        with pl.Config(
            tbl_rows=max_rows,
            tbl_cols=10,
            fmt_str_lengths=44,
            tbl_width_chars=WIDE,
            tbl_hide_dataframe_shape=True,
        ):
            print(summary)

    residual = gaps["residual"]
    if residual.height:
        by_column = residual.group_by("column").len().sort("len", descending=True)
        # 显示文字：待解释的缺口：有 `{residual.height:,}` 个缺失值无法用任何声明解释
        print(f"residual to explain: {residual.height:,} value(s) no declaration accounts for")
        with pl.Config(tbl_rows=max_rows, tbl_hide_dataframe_shape=True):
            print(by_column)
    else:
        # 显示文字：没有待解释的缺口，每个空值都位于声明的预期位置
        print("residual to explain: none - every null sits where a declaration puts it")


def render_cross_sectional_dispersion(report: dict, *, max_rows: int = 20) -> None:
    # 中文说明
    # 打印 ``cross_sectional_dispersion`` 报告，先给出判定结果，再列出退化的时段。
    #
    # 先给出退化时段的占比，因为读者会依据这个数字采取行动。随后列出退化的各个时段，
    # 因为仅凭占比看不出它们是否集中在样本的一端：三个时段都在开头是预热期，
    # 三个时段分散各处则是另一回事。
    """Print a ``cross_sectional_dispersion`` report: the verdict, then the offenders.

    The share leads because it is the number a reader acts on, and the degenerate
    sessions follow because a share alone does not say whether they cluster at one end
    of the sample - three at the start is a warmup, three scattered is something else.
    """
    s = report["summary"]
    per_session = report["per_session"]

    if not s["n_rankable_sessions"]:
        # 显示文字：`{s['value']}`：每个时段至多只有一个实体，没有可供排序的对象
        print(f"{s['value']}: no session carries more than one entity - nothing to rank")
        return

    share = s["share_degenerate"]
    # 显示文字：`{s['value']}`：有 `{s['n_degenerate']:,}` 个时段无法排出先后，可排序时段共 `{s['n_rankable_sessions']:,}` 个（占比 `{share:.2%}`），判定阈值为 eps=`{s['eps']:g}`
    print(
        f"{s['value']}: {s['n_degenerate']:,} of {s['n_rankable_sessions']:,} rankable "
        f"session(s) rank nothing ({share:.2%}), at eps={s['eps']:g}"
    )
    if s["n_sessions"] != s["n_rankable_sessions"]:
        skipped = s["n_sessions"] - s["n_rankable_sessions"]
        # 显示文字：有 `{skipped:,}` 个时段仅含一个实体，既不计入退化时段，也不计入非退化时段
        print(f"  {skipped:,} session(s) carry a single entity and are not counted either way")
    # 显示文字：各可排序时段的截面标准差：最小值 `{s['min_std']:.3e}`，中位数 `{s['median_std']:.3e}`
    print(
        f"  cross-sectional std across rankable sessions: min {s['min_std']:.3e}, "
        f"median {s['median_std']:.3e}"
    )

    offenders = per_session.filter(pl.col("degenerate"))
    if offenders.height:
        # 显示文字：以下显示 `{min(offenders.height, max_rows):,}` 个退化时段，共 `{offenders.height:,}` 个：
        print(f"  the {min(offenders.height, max_rows):,} shown of {offenders.height:,}:")
        with pl.Config(tbl_rows=max_rows, tbl_width_chars=WIDE, tbl_hide_dataframe_shape=True):
            print(offenders.head(max_rows))
    else:
        # 显示文字：每个可排序时段的预测都能为该时段截面上的实体排出先后
        print("  every rankable session orders its cross-section")
