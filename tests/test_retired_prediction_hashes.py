# 中文说明
# 某一代预测一旦在其自身的发布名称下被后续版本取代，就已退役。
#
# 使用修正后的输入产物重新拟合，会生成新的预测标识，
# 并发布取代上一个快照的新快照。已退役的行仍保留在
# ``training_runs`` 和 ``prediction_sets`` 中，因为这些记录是查证哪些预测被取代的依据。
# 只有 ``official_populations`` 指明当前生效的是哪一代。因此，直接联接结果表的读取程序
# 会在研究中只有一条有效记录的地方读到两行，
# 而且无法根据数值区分它们，因为仅变更一项已声明输入的重新拟合
# 会使每个指标都保持逐比特一致。
#
# 是否退役要按发布名称分别判断。同一个预测标识可以合理地列在多个名称下，
# 例如模型家族自身的预测集合、后续阶段冻结的整个案例的预测集合，或缩小运行范围后
# 单独生成的快照。这些快照冻结的时间不同，因此其中某个快照仍会列出
# 已被其自身发布方取代的一代预测。如果改用并集判断是否退役，
# 这一代预测仍可参与排名。2026-10-16 在 fx_pairs 上查出的正是这个缺陷：
# 第 12 章中，fx_pairs 的 TabM 单元格用的是已退役的拟合结果。
"""A retired generation is one its own publishing name has moved past.

Refitting under a corrected input artifact produces new prediction identities and
publishes a snapshot that supersedes the previous one. The retired rows stay in
``training_runs`` and ``prediction_sets``, because the record of what was replaced is
evidence; only ``official_populations`` says which generation is in force. A reader
that joins the result tables directly therefore sees two rows where the study has one,
and cannot separate them on the numbers, because a refit that changes only a declared
input leaves every metric bit-identical.

The question is asked per name. The same prediction identity is legitimately listed
under several names - a family's own population, a case-wide one a later stage froze, a
narrowed run's own snapshot - and those snapshots are frozen at different times, so one
of them goes on listing a generation its own publisher has replaced. Deciding retirement
from the union instead keeps that generation rankable, which is the defect measured on
fx_pairs on 2026-10-16: the chapter-12 TabM cell for fx_pairs was the retired fit.
"""

import json
import sqlite3

import pytest

from case_studies.research.population import retired_prediction_hashes

FAMILY = "fx_pairs:fwd_ret_1d+fwd_ret_5d+fwd_ret_21d:tabular_dl"
CASE_WIDE = "fx_pairs:validation-predictions"


def _registry(rows):
    # 中文说明
    # 内存中的注册表，每个条目在 official_populations 中对应一行。
    #
    # ``name`` 既是真实表结构的一部分，也是判断是否退役的依据，因此缺少它的测试夹具
    # 具有实际流水线不可能生成的数据结构。
    """An in-memory registry holding one official_populations row per entry.

    ``name`` is part of the real schema and part of the question, so a fixture without it
    is a shape the pipeline cannot produce.
    """
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE official_populations (population_hash TEXT, name TEXT NOT NULL, "
        "supersedes_hash TEXT, member_kind TEXT, snapshot_json TEXT)"
    )
    for population_hash, name, supersedes, kind, members in rows:
        db.execute(
            "INSERT INTO official_populations VALUES (?, ?, ?, ?, ?)",
            (population_hash, name, supersedes, kind, json.dumps({"members": list(members)})),
        )
    return db


def test_a_registry_with_no_populations_table_retires_nothing():
    # 在刚克隆的仓库中，Git 会忽略 run_log/，因此读取程序最初连一张表也看不到。
    db = sqlite3.connect(":memory:")
    assert retired_prediction_hashes(db) == set()


def test_a_single_generation_retires_nothing():
    db = _registry([("gen1", FAMILY, None, "prediction", ["a", "b"])])
    assert retired_prediction_hashes(db) == set()


def test_a_superseded_generations_members_are_retired():
    db = _registry(
        [
            ("gen1", FAMILY, None, "prediction", ["old_a", "old_b"]),
            ("gen2", FAMILY, "gen1", "prediction", ["new_a", "new_b"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"old_a", "old_b"}


def test_a_member_carried_into_the_new_generation_is_not_retired():
    # 重新拟合会改变部分标识，其余标识保持不变。只要新快照仍包含某个标识，
    # 它就仍然有效，无论旧快照如何记录。
    db = _registry(
        [
            ("gen1", FAMILY, None, "prediction", ["kept", "moved_old"]),
            ("gen2", FAMILY, "gen1", "prediction", ["kept", "moved_new"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"moved_old"}


def test_a_hash_in_no_population_is_not_retired():
    # 没有任何记录声明它已被取代，而且注册表中可能存有某项研究
    # 从未以任何名称发布过的结果。
    db = _registry([("gen1", FAMILY, None, "prediction", ["published"])])
    assert "unpublished" not in retired_prediction_hashes(db)


def test_a_three_generation_chain_retires_all_but_the_tip():
    db = _registry(
        [
            ("gen1", FAMILY, None, "prediction", ["a1"]),
            ("gen2", FAMILY, "gen1", "prediction", ["a2"]),
            ("gen3", FAMILY, "gen2", "prediction", ["a3"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"a1", "a2"}


def test_backtest_populations_do_not_retire_prediction_hashes():
    # 不同类型的成员共用一张表和一个命名空间。回测快照被取代，
    # 并不能说明某个预测标识是否已退役。
    db = _registry(
        [
            ("bt1", "fx_pairs:backtests", None, "backtest", ["shared"]),
            ("bt2", "fx_pairs:backtests", "bt1", "backtest", ["other"]),
            ("pred1", FAMILY, None, "prediction", ["shared"]),
        ]
    )
    assert retired_prediction_hashes(db) == set()


def test_two_independent_current_generations_both_stay_live():
    # 两个名称各有自己的版本链：一个名称下发生替换，不能使
    # 另一个名称下的成员退役。
    db = _registry(
        [
            ("a1", FAMILY, None, "prediction", ["a_old"]),
            ("a2", FAMILY, "a1", "prediction", ["a_new"]),
            ("b1", CASE_WIDE, None, "prediction", ["b_only"]),
        ]
    )
    retired = retired_prediction_hashes(db)
    assert retired == {"a_old"}
    assert "b_only" not in retired


def test_a_live_snapshot_under_another_name_does_not_un_retire_a_refit():
    # 中文说明
    # 这是 fx_pairs 的情形，也是按全局并集判断时出错的情形。
    #
    # ``08_tabular_dl`` 发布模型家族自身的预测集合，并在重新拟合时将其更新到新一代。
    # ``13_backtest`` 发布涵盖所有模型家族预测的案例级集合，
    # 上次运行是在九月，因此其当前快照仍将已被取代的那一代 TabM 预测
    # 与其他模型家族的有效预测集一同列出。使这些成员退役的是重新拟合。
    # 一个无人重新运行更新的快照，不能使它们继续有效。
    """The fx_pairs shape, and the one the global form got wrong.

    ``08_tabular_dl`` publishes the family's own population and advances it on a refit.
    ``13_backtest`` publishes a case-wide population over every family's predictions and
    was last run in September, so its live snapshot still lists the superseded TabM
    generation beside the other families' live sets. The refit is what retires those
    members; a snapshot nobody has re-run cannot keep them current.
    """
    db = _registry(
        [
            ("fam1", FAMILY, None, "prediction", ["tabm_old_1", "tabm_old_2"]),
            ("fam2", FAMILY, "fam1", "prediction", ["tabm_new_1", "tabm_new_2"]),
            ("wide1", CASE_WIDE, None, "prediction", ["tabm_old_1", "tabm_old_2", "gbm_live"]),
        ]
    )
    retired = retired_prediction_hashes(db)
    assert retired == {"tabm_old_1", "tabm_old_2"}
    # 同一个过时快照中，其他模型家族的成员不受影响，
    # 因为它们在任何发布名称下都未被取代。
    assert "gbm_live" not in retired


def test_a_case_wide_snapshot_that_was_re_run_carries_the_new_generation():
    # 中文说明
    # 这是加密货币案例的情形，同一条规则必须保持其结果不变。
    #
    # 在该案例中，模型家族的笔记本也会更新案例级集合，因此两个名称都指向
    # 新一代，只有旧一代退役。这项修复不会让重新运行的下游阶段
    # 本身成为判定成员退役的依据。
    """The crypto shape, which the same rule has to leave alone.

    There the family notebook advances the case-wide population too, so both names name
    the new generation and only the old one is retired. Nothing about the fix turns a
    re-run downstream stage into a source of retirement.
    """
    db = _registry(
        [
            ("fam1", FAMILY, None, "prediction", ["tabm_old"]),
            ("fam2", FAMILY, "fam1", "prediction", ["tabm_new"]),
            ("wide1", CASE_WIDE, None, "prediction", ["tabm_old", "gbm_live"]),
            ("wide2", CASE_WIDE, "wide1", "prediction", ["tabm_new", "gbm_live"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"tabm_old"}


def test_a_lineage_the_reduction_cannot_read_raises_rather_than_retiring_nothing():
    # 中文说明
    # 版本沿革无法读取，与版本沿革为空，是两种不同的结果。
    #
    # 捕获所有 ``OperationalError`` 会把表结构不匹配误判为“尚未发布任何内容”。
    # 这种情况最难被这里的各个读取程序发现：程序会让
    # 两代预测都参与排名，却不报错。现在改为查询
    # ``sqlite_master`` 来判断表是否缺失，因此只有表确实不存在时才会因此返回空集。
    """An unreadable lineage and an empty one are different answers.

    Catching every ``OperationalError`` read a schema mismatch as "nothing has been
    published", which is the shape every reader here is least able to detect: it ranks
    both generations and reports no error. The missing-table case is answered from
    ``sqlite_master`` instead, so only a real absence returns an empty set.
    """
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE official_populations (population_hash TEXT, supersedes_hash TEXT, "
        "member_kind TEXT, snapshot_json TEXT)"
    )
    db.execute(
        "INSERT INTO official_populations VALUES (?, ?, ?, ?)",
        ("gen1", None, "prediction", json.dumps({"members": ["a"]})),
    )
    with pytest.raises(sqlite3.OperationalError):
        retired_prediction_hashes(db)
