# 中文说明
# 模型族比较表必须基于筛选时使用的同一总体给出结果。
#
# `best` 和 `compare_allocators` 都接受 `prediction_hashes` 参数，`compare_families` 此前却不接受。因此，即使笔记本将参数搜索和候选名单都限定在仍在使用的变体内，报告各模型族的中位数时仍会计入所有已登记的行，包括已退役的版本。这样一来，两张表的统计口径必然不一致：排名第一的变体选自一个总体，而它所属模型族的汇总统计却基于另一个总体。
#
# 由于存在覆盖率门槛，问题不只是行数不对。`full_coverage_prediction_sql` 只保留 `ic_n_days` 达到所在 `(split, family, label)` 分组最大值的行。这个最大值必须在查询指定的总体内求取，否则，一个已退役的全覆盖版本就可能定下一个门槛，把同族中所有仍在使用的行都排除在外，导致整个模型族从比较表中消失。
"""The family table has to answer over the same population the selection ran on.

`best` and `compare_allocators` take `prediction_hashes`; `compare_families` did not, so a
notebook that scoped its sweep and its shortlist to the live population still reported family
medians computed over every registered row, retired generations included. The two tables then
disagree by construction: the leader comes from one population and the family it belongs to is
summarised over another.

The coverage bar is the part that makes this more than a row count. `full_coverage_prediction_sql`
keeps only the rows whose `ic_n_days` equals the maximum for their `(split, family, label)`, and
that maximum has to be taken within the population being asked about - otherwise a retired
full-coverage generation sets a bar that excludes every live row of its own family, and the
family disappears from its own comparison.
"""

from __future__ import annotations

import sqlite3

import polars as pl

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.uncertainty import cohort_member_digest
from tests.test_full_coverage_selection import _build_registry

# `deflated_sharpe` 会为排名第一的变体查找已登记的队列记录。如果没有这样的记录，每个变体的选择偏差相关列都会显示 NULL。本测试夹具构造的正是这种情形：这里检验的是表中哪些变体参与排名，而不是表为它们算出了什么。
_COHORT_METRICS = """
    CREATE TABLE IF NOT EXISTS cohort_metrics (
        cohort_type TEXT, stage TEXT, leader_hash TEXT, k_variants INTEGER,
        member_digest TEXT,
        n_trials_effective_mp REAL, n_trials_effective_er REAL,
        dsr_raw REAL, dsr_raw_pvalue REAL, dsr_mp REAL, dsr_mp_pvalue REAL,
        dsr_er REAL, dsr_er_pvalue REAL, expected_max_sharpe_er REAL,
        ras_leader REAL, ras_pvalue REAL, reality_check_pvalue REAL, pbo REAL
    );
"""


def _explorer(tmp_path):
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.executescript(_COHORT_METRICS)
    return BacktestExplorer("test", case_dir=case_dir)


def test_the_unscoped_table_is_unchanged(tmp_path) -> None:
    families = _explorer(tmp_path).compare_families()
    assert dict(zip(families["family"], families["n"], strict=True)) == {
        "gbm": 2,
        "tabular_dl": 1,
    }


def test_a_scoped_table_counts_only_the_population(tmp_path) -> None:
    families = _explorer(tmp_path).compare_families(prediction_hashes=["full_a", "tabular"])
    assert dict(zip(families["family"], families["n"], strict=True)) == {
        "gbm": 1,
        "tabular_dl": 1,
    }


def test_the_coverage_bar_is_taken_inside_the_population(tmp_path) -> None:
    # 中文说明
    # `partial` 在 `gbm` 中覆盖率最低，也是该总体中唯一的 gbm 行。
    #
    # 不限定范围时，它会被剔除，因为它达不到 `full_a` 和 `full_b` 定下的门槛。限定范围后，门槛由它自身的覆盖率决定。此时再剔除它，就不只是缩小比较范围，而是会将整个模型族排除在比较之外。
    """`partial` has the lowest coverage in `gbm` and is the only gbm row in this population.

    Unscoped it is dropped, because `full_a` and `full_b` set a bar it does not meet. Scoped,
    the bar is its own, and dropping it here would erase the family from the comparison
    entirely rather than narrowing it.
    """
    families = _explorer(tmp_path).compare_families(prediction_hashes=["partial", "tabular"])
    assert dict(zip(families["family"], families["n"], strict=True)) == {
        "gbm": 1,
        "tabular_dl": 1,
    }


def test_an_empty_population_compares_nothing(tmp_path) -> None:
    assert _explorer(tmp_path).compare_families(prediction_hashes=[]).is_empty()


def test_the_deflated_sharpe_table_counts_only_the_population(tmp_path) -> None:
    # 中文说明
    # K 表示“尝试过多少个变体”，已退役的版本不在其中。
    #
    # 不限定范围时，表会将已退役的回测与仍在使用的回测一同排名。因此，被校正选择偏差的第一名可能是发布者自己已经替换掉的配置，而用于计算校正值的试验次数也把它算在内。
    """K is "how many variants were tried", and a retired generation is not one of them.

    Left unscoped the table ranks retired backtests beside live ones, so the leader whose
    selection bias is being corrected can be a configuration its own publisher has replaced,
    and the correction is computed against a trial count that includes it.
    """
    explorer = _explorer(tmp_path)

    assert explorer.deflated_sharpe(top_n=10).height == 3
    scoped = explorer.deflated_sharpe(top_n=10, prediction_hashes=["full_a", "tabular"])
    assert scoped.height == 2
    assert set(scoped["source"].to_list()) == {"gbm/full_a", "tabular_dl/tabular"}


def test_the_search_context_counts_only_the_population(tmp_path) -> None:
    # 中文说明
    # 要回答“第一名究竟有多出众”，需要看实际做过哪些试验。
    #
    # 已退役版本的回测仍有登记，因此，不限定范围就计数，会用比产生候选名单的实际搜索范围更大的范围来衡量筛选结果。第一名的百分位也会按一个它从未参与比较的分布来计算。
    """ "How exceptional is the leader" is a question about the trials that were run.

    A retired generation's backtests are still registered, so an unscoped count prices the
    selection against a sweep larger than the one the shortlist was drawn from - and the
    leader's percentile is computed within a distribution it was never compared against.
    """
    explorer = _explorer(tmp_path)

    assert explorer.search_context()["total"] == 3
    assert explorer.search_context(prediction_hashes=["full_a", "tabular"])["total"] == 2
    assert explorer.search_context(prediction_hashes=[]) == {}


def _register_family_cohort(
    case_dir, prediction_hash: str, *, k_variants: int, members: list[str] | None = None
) -> None:
    # 中文说明
    # 为基于 *prediction_hash* 的回测登记一条 `cohort_metrics` 记录。
    #
    # 写入 `k_variants` 时不依赖实际存在的行，因为这正是要测试的情形：校正值是在搜索范围较广时计算的，后来的一次搜索缩小了总体，表中却长期保留着原来的校正值。
    """Register a `cohort_metrics` row for the backtest on *prediction_hash*.

    `k_variants` is written independently of the rows actually present, because that is the
    situation under test: the correction was computed when the sweep was wider, and the table
    keeps it long after a later sweep narrowed the population.
    """
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        (leader_hash,) = db.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ?",
            (prediction_hash,),
        ).fetchone()
        db.execute(
            "INSERT INTO cohort_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "family",
                "signal",
                leader_hash,
                k_variants,
                cohort_member_digest(members) if members is not None else None,
                1.5,
                1.5,
                0.9,
                0.01,
                0.9,
                0.01,
                0.9,
                0.01,
                0.4,
                0.8,
                0.02,
                0.03,
                0.25,
            ),
        )


def _row(table, source: str) -> dict:
    return table.filter(pl.col("source") == source).row(0, named=True)


def test_a_cohort_matching_the_population_reports_its_correction(tmp_path) -> None:
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.executescript(_COHORT_METRICS)
    # 不限定范围时，gbm 有两个全覆盖变体，校正值正是基于这两个变体计算的，因此此时存储的队列就是参与排名的队列。
    _register_family_cohort(case_dir, "full_a", k_variants=2)

    row = _row(BacktestExplorer("test", case_dir=case_dir).deflated_sharpe(top_n=10), "gbm/full_a")

    assert row["is_best"] is True
    assert row["deflated_sharpe"] == 0.9
    assert row["pbo"] == 0.25
    assert row["k_variants"] == 2
    assert row["k_variants_scoped"] is None


def test_a_correction_computed_over_a_wider_cohort_is_withheld_from_the_scoped_table(
    tmp_path,
) -> None:
    # 中文说明
    # 这里测试的缺陷是：限定了 `best` 的范围，读取 `cohort_metrics` 时却没有限定范围。
    #
    # 折减夏普比率会根据尝试过的变体数量校正夏普比率。限定范围会排除一部分变体，因此，计算已存校正值所用的试验次数严格大于读者实际据以筛选的试验次数。在这里报告这个值，等于描述了一次并未发生的搜索。错报校正值只是看得见的一半问题。更危险的是，如果限定范围后的第一名从未在更大的队列中排过第一，它就根本没有对应的队列记录，看起来也就无需校正。两种计数都予以保留，读者便能看出校正值对应的是哪个总体。
    """The defect this covers: scoping `best` and reading `cohort_metrics` unscoped.

    A deflated Sharpe is a correction for how many variants were tried. Scoping removes
    variants, so the stored correction was computed against strictly more trials than the
    reader selected from, and reporting it here would describe a sweep that did not happen.
    Reporting it is the visible half; the dangerous half is that a scoped leader which was
    never the wider cohort's leader gets no row at all and so appears to need no correction.
    Both counts survive so the reader can see which population the correction belonged to.
    """
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.executescript(_COHORT_METRICS)
    _register_family_cohort(case_dir, "full_a", k_variants=2)

    scoped = BacktestExplorer("test", case_dir=case_dir).deflated_sharpe(
        top_n=10, prediction_hashes=["full_a", "tabular"]
    )
    row = _row(scoped, "gbm/full_a")

    assert row["is_best"] is True, "it is still the cohort's registered leader"
    assert row["deflated_sharpe"] is None
    assert row["dsr_pvalue"] is None
    assert row["significant"] is None
    assert row["pbo"] is None
    assert row["reality_check_pvalue"] is None
    assert row["k_variants"] == 2, "the count the stored correction was computed over"
    assert row["k_variants_scoped"] == 1, "the count in hand: scoping left one gbm variant"
    assert row["sharpe"] is not None, "the uncorrected Sharpe is unaffected by scoping"


def _backtest_hash_for(case_dir, prediction_hash: str) -> str:
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        (value,) = db.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ?",
            (prediction_hash,),
        ).fetchone()
    return value


def test_a_cohort_of_the_same_size_but_different_members_is_withheld(tmp_path) -> None:
    # 中文说明
    # 成员数量相同并不意味着队列相同，只有核对成员才能判定。
    #
    # 已存的校正值是基于两个变体计算的。读者指定的 gbm 队列也恰好包含两个变体。只检查 `k_variants` 就会判定匹配，并报告折减夏普比率、PBO 和现实检验的 p 值。然而，计算这些指标的队列包含一个读者已排除的变体，却缺少一个读者已纳入的变体。
    """Equal counts are not the same cohort, and only the members can say so.

    The stored correction was computed over two variants. The reader scopes to a gbm cohort
    that also holds two. A check on `k_variants` accepts that and reports a deflated Sharpe,
    a PBO and a reality-check p-value computed over a cohort holding a variant the reader
    excluded and missing one it included.
    """
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.executescript(_COHORT_METRICS)
    scoped_pair = ["full_a", "full_b", "tabular"]
    live_members = [
        _backtest_hash_for(case_dir, "full_a"),
        _backtest_hash_for(case_dir, "full_b"),
    ]
    other_members = [
        _backtest_hash_for(case_dir, "full_a"),
        _backtest_hash_for(case_dir, "tabular"),
    ]

    _register_family_cohort(case_dir, "full_a", k_variants=2, members=live_members)
    matched = _row(
        BacktestExplorer("test", case_dir=case_dir).deflated_sharpe(
            top_n=10, prediction_hashes=scoped_pair
        ),
        "gbm/full_a",
    )
    assert matched["k_variants_scoped"] == 2
    assert matched["deflated_sharpe"] == 0.9, "same members, so the correction applies"

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("DELETE FROM cohort_metrics")
    _register_family_cohort(case_dir, "full_a", k_variants=2, members=other_members)
    swapped = _row(
        BacktestExplorer("test", case_dir=case_dir).deflated_sharpe(
            top_n=10, prediction_hashes=scoped_pair
        ),
        "gbm/full_a",
    )

    assert swapped["k_variants"] == 2
    assert swapped["k_variants_scoped"] == 2, "same size, so a count check accepts it"
    assert swapped["deflated_sharpe"] is None, "different members, so it must not"
    assert swapped["dsr_pvalue"] is None
    assert swapped["pbo"] is None
    assert swapped["sharpe"] is not None, "the uncorrected Sharpe is unaffected"


def test_a_rebuild_scoped_to_the_population_leaves_the_retired_out(tmp_path) -> None:
    # 中文说明
    # 发现队列已过时只完成了一半工作：重建时还必须避免把它原样写回。
    #
    # `compute_and_register` 此前会列出所有已登记的验证集预测。因此，如果笔记本发现某些行的第一名来自已退役版本，或计算这些行时计入了已退役版本，那么即使请求重建，得到的也仍是原来的总体和原来的行。
    """Detecting a stale cohort is only half of it: the rebuild must not write it back.

    `compute_and_register` listed every registered validation prediction, so a notebook
    that found rows led by or computed over a retired generation and asked for a rebuild
    got the same population and the same rows.
    """
    from case_studies.utils.cohort_metrics import _list_family_cohorts

    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        unscoped = {
            (stage, label, family): sorted(hashes)
            for stage, label, family, hashes in _list_family_cohorts(db)
        }
        scoped = {
            (stage, label, family): sorted(hashes)
            for stage, label, family, hashes in _list_family_cohorts(
                db, None, ["full_a", "tabular"]
            )
        }

    assert unscoped, "the fixture has cohorts to begin with"
    assert all(len(h) >= 2 for h in unscoped.values())
    # gbm 队列去掉 full_b 后，成员不足两个，在这个总体内便不再构成队列。它原本会附带的校正值对应的是一次范围更广的搜索。
    assert not any(family == "gbm" for _, _, family in scoped)
