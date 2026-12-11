# 中文说明
# 因果模型重新拟合后，必须能恢复到结果可解析的状态，但此前没有测试验证这一点。
#
# `CausalResult.one` 将一个标签解析为唯一的当前标识。修改 `case_studies/utils/causal.py` 后重新拟合，会产生第二个标识。此前，注册表无法判断哪个标识有效：既没有记录替代关系的列，也没有消除歧义的判定规则或按时间先后选择的规则。`cme_futures` 重新运行 `11_causal_dml` 后就出现了这种情况：两个标签对应四条规范记录。随后，`12_model_analysis` 以退出码 1 终止，只有手动编辑注册表才能继续。
#
# 这一机制沿用了 `official_populations` 的做法：如果沿用已有名称，但总体发生了变化，就必须指明被替代总体的哈希值。这里刻意没有把选择最新记录作为后备方案：快速重新拟合时，`created_at` 的值可能相同，而且注册表其余部分完全按规格寻址，这会成为唯一一条按时间先后选择的规则。
#
# `tests/test_causal_result_read.py` 中的四项测试没有一项覆盖两个标识并存的情况；它们检查的都是反驳检验的抽样次数。正是这个测试缺口让问题进入了发布版本。
"""A causal refit has to be recoverable, and nothing tested that it was.

`CausalResult.one` resolves a label to exactly one current identity. A refit under a
changed `case_studies/utils/causal.py` produces a second, and before this the registry
had no way to say which one is live: no supersedes column, no tiebreak, no recency rule.
`cme_futures` reached that state after re-running `11_causal_dml` - four canonical rows
for two labels - and `12_model_analysis` exited 1 with no way forward but hand-editing
the registry.

The mechanism mirrors `official_populations`, where a changed population under an
existing name must name the hash it supersedes. Recency is deliberately not the fallback:
`created_at` ties on a fast refit, and it would be the only recency rule in a registry
that is otherwise entirely spec-addressed.

Not one of the four tests in `tests/test_causal_result_read.py` covers two identities;
they are all about the refutation draw count. That absence is why this shipped.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from case_studies.research.causal import CausalResult
from case_studies.utils.registry.registration import (
    declare_causal_supersedes,
    register_causal_run,
)

SPEC = '{"family":"causal_dml","identity_version":3}'
LABEL = "fwd_ret_5d"


def _register(case_dir, causal_hash, *, effect=-0.02, supersedes=None) -> None:
    register_causal_run(
        "test_case",
        causal_hash,
        label=LABEL,
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_effect=effect,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=1 / 101,
        refutation_n_successful=100,
        spec_json=SPEC,
        notebook="11_causal_dml",
        started_at="first",
        elapsed_s=1.0,
        supersedes_hash=supersedes,
        case_dir=case_dir,
    )


def _study(case_dir):
    # `CausalResult` 查询规范记录时会读取 `release_case_root`：基于发布版本打开的工作区起初只有一个空的 run_log，因此发布版本登记的结果只存在于发布目录中。让它指向同一目录，就表示“没有独立的发布目录”，tmp_path 注册表正属于这种情况。
    return SimpleNamespace(
        root=case_dir,
        output_root=None,
        release_case_root=case_dir,
        storage_root=lambda _tier: case_dir,
    )


def test_one_identity_resolves(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")

    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_first"


def test_a_second_identity_is_refused_at_the_write(tmp_path) -> None:
    # 中文说明
    # 错误应在引发问题的那次运行中报出，而不应拖到下游笔记本。
    #
    # 实际发生的情况是，登记时没有限制，直到读取时才报错。这样一来，报错比引发错误的操作晚了几个小时，而且出现在另一个笔记本中。
    """Where the failure belongs: the run that caused it, not a downstream notebook.

    Registering freely and failing at read time is what actually happened, and it puts
    the error hours away from its cause and in a different notebook.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")

    with pytest.raises(ValueError, match="SUPERSEDES_CAUSAL"):
        _register(case_dir, "causal_second", effect=-0.03)


def test_a_declared_refit_retires_its_predecessor(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")

    resolved = CausalResult.one(_study(case_dir), label=LABEL)
    assert resolved.hash == "causal_second"
    assert resolved.metrics["dml_effect"] == pytest.approx(-0.03)


def test_a_chain_of_two_refits_resolves_to_the_tip(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")
    _register(case_dir, "causal_third", effect=-0.04, supersedes="causal_second")

    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_third"


def test_superseding_something_that_is_not_current_is_refused(tmp_path) -> None:
    # 中文说明
    # 替代声明既要记录，也要校验。
    #
    # 否则，如果前驱标识拼错了，或者前驱已经失效，新旧两次运行就会同时有效。这正是整套机制要防止的状态，却偏偏会通过看似已经得到处理的那条路径出现。
    """The declaration is checked, not just recorded.

    A typo'd or already-retired predecessor would otherwise leave the newer run live and
    the older one live too, which is the state this whole mechanism exists to prevent -
    reached by the one route that looks like it was handled.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")

    with pytest.raises(ValueError, match="not a current canonical identity"):
        _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_typo")


def test_a_run_cannot_supersede_itself(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    with pytest.raises(ValueError, match="cannot supersede itself"):
        _register(case_dir, "causal_first", supersedes="causal_first")


def test_a_registry_written_before_the_column_can_still_be_read(tmp_path) -> None:
    # 中文说明
    # `CausalResult.one` 通过普通连接读取数据，不经过会执行迁移的连接函数。
    #
    # 如果无条件引用 `supersedes_hash`，读取任何在该列出现之前写入的注册表都会引发 OperationalError。此前 `refutation_n_successful` 就引发过同样的问题，因此读取时要先检查列是否存在，不能假定它一定存在。
    """`CausalResult.one` reads through a plain connection, not the migrating opener.

    Naming `supersedes_hash` unconditionally would raise OperationalError on every
    registry written before it existed - the same defect `refutation_n_successful`
    caused once already, and the reason that read probes rather than assumes.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("ALTER TABLE causal_runs DROP COLUMN supersedes_hash")

    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_first"


def test_two_undeclared_identities_say_what_to_do(tmp_path) -> None:
    # 中文说明
    # cme_futures 遗留下来的状态，以及读取时能从中得到的信息。
    #
    # 上面在写入时拒绝登记的做法可以防止今后再出现这种情况，但生产注册表中已经存在四条这样的记录。报错信息必须列出候选标识并指明参数，因为看到它的人正在运行下游笔记本。
    """The state cme_futures was left in, and what a reader gets out of it.

    The write-time refusal above stops this arising from here on, but four rows already
    exist in a production registry. The message has to name the candidates and the
    parameter, because the person reading it is in the downstream notebook.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO causal_runs (causal_hash, label, spec_json, created_at) "
            "VALUES ('causal_second', ?, ?, 'now')",
            (LABEL, SPEC),
        )

    with pytest.raises(ValueError, match="resolved to 2 identities") as raised:
        CausalResult.one(_study(case_dir), label=LABEL)
    assert "SUPERSEDES_CAUSAL" in str(raised.value)
    assert "causal_first" in str(raised.value)


def test_reproducing_a_retired_identity_leaves_the_tip_alone(tmp_path) -> None:
    # 中文说明
    # 用检出的旧版代码复现已发布的数值时，不得扰乱替代链。
    """An older checkout reproducing a published number must not disturb the chain."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")

    _register(case_dir, "causal_first")

    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_second"


def test_a_retired_identity_cannot_declare_it_retires_its_own_successor(tmp_path) -> None:
    # 中文说明
    # 否则，两条记录最终都会失效，读取时连一个标识也解析不出来。
    #
    # 复现较早的运行时，如果 SUPERSEDES_CAUSAL 仍设为*较新*运行所用的值，就可能出现这种情况：笔记本会保留参数值，哈希值却会变化。这比两个标识并存更糟，因为报错信息不会列出任何候选标识。
    """Otherwise both rows end up retired and the reader resolves to zero.

    Reachable by reproducing an older run with SUPERSEDES_CAUSAL still set to the value
    the *newer* run used - the parameter is sticky in a notebook, the hash is not. A
    worse state than the two-identity one, because the error names no candidates.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")

    with pytest.raises(ValueError, match="already retired"):
        _register(case_dir, "causal_first", supersedes="causal_second")


def test_a_re_registration_without_a_declaration_does_not_clear_one(tmp_path) -> None:
    # 中文说明
    # 只填一次的约束不仅适用于 UPDATE，也必须适用于 ON CONFLICT 路径。
    #
    # 迁移回填会走到这条路径：如果某条记录中 refutation_n_successful 的存储值为 NULL，用实际值重新登记该记录时，就会跳过提前返回，执行插入操作。如果这次插入用 NULL 覆盖原有声明，此前被它替代的记录就会重新生效，读取时就会看到两条有效记录。
    """Fill-once has to hold on the ON CONFLICT path too, not only the UPDATE.

    The route in is the migration backfill: a row stored with a NULL
    refutation_n_successful is re-registered with a real one, which skips the early
    return and reaches the insert. If that insert wrote NULL over the declaration, the
    row it retired would go live again and the reader would see two.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "UPDATE causal_runs SET refutation_n_successful = NULL WHERE causal_hash = ?",
            ("causal_second",),
        )

    _register(case_dir, "causal_second", effect=-0.03)

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        stored = db.execute(
            "SELECT supersedes_hash, refutation_n_successful FROM causal_runs "
            "WHERE causal_hash = ?",
            ("causal_second",),
        ).fetchone()
    assert stored == ("causal_first", 100)
    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_second"


# ---------------------------------------------------------------------------
# 读取时用于解析标识的记录，实际由这条路径生成。
#
# 以上测试都直接调用 `register_causal_run`。笔记本则调用 `study.causal(...).run()`，这一调用会经过 `run_resolved_causal_request`。如果只在底层函数中强制校验，却不让这条路径传入声明，就会把原本可恢复的读取错误变成丢失拟合结果的写入错误：拟合完成后，登记操作抛出异常，唯一的出路是手动编辑注册表。这个问题是在代码审查时发现的，因此在这里补上相应的测试。
# ---------------------------------------------------------------------------

_CANNED = {
    "dml_result": {
        "theta": 0.02,
        "se_hac": 0.01,
        "n_obs": 120,
        # `manual_dml_timeseries` 总会返回这个值，而 `run_resolved_causal_request` 读取时不设默认值，因此缺失值会暴露为错误，不会悄悄以 NULL 写入记录。
        "covariance_type": "driscoll_kraay",
    },
    "p_value_hac": 0.04,
    "naive_effect": 0.03,
    "confounding_bias_pct": 50.0,
    "refutation": {"empirical_p": 0.1, "n_successful": 100},
    "started_at": "2026-08-15T00:00:00+00:00",
    "elapsed_s": 1.0,
}


def _refit_under_a_changed_causal_module(monkeypatch, version: int) -> None:
    # 中文说明
    # 用新版本的因果计算代码运行同一请求。
    """Run the same request against a new causal computation version."""
    from case_studies.utils import causal as causal_module

    monkeypatch.setattr(causal_module, "run_dml_analysis", lambda *a, **k: dict(_CANNED))
    monkeypatch.setattr(
        causal_module, "_causal_source_identity", lambda: {"causal_runner": version}
    )


def test_a_refit_through_the_request_path_is_refused_without_a_declaration(
    tmp_path, monkeypatch
) -> None:
    from tests.test_causal_adapter import _causal_fixture

    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    _refit_under_a_changed_causal_module(monkeypatch, 1)
    first = study.causal(method="dml", label=label.name).run()

    _refit_under_a_changed_causal_module(monkeypatch, 2)
    with pytest.raises(ValueError, match="SUPERSEDES_CAUSAL"):
        study.causal(method="dml", label=label.name).run()

    assert CausalResult.one(study, label=label.name).hash == first.hash


def test_a_refit_through_the_request_path_can_declare_what_it_retires(
    tmp_path, monkeypatch
) -> None:
    from tests.test_causal_adapter import _causal_fixture

    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    _refit_under_a_changed_causal_module(monkeypatch, "a" * 64)
    first = study.causal(method="dml", label=label.name).run()

    _refit_under_a_changed_causal_module(monkeypatch, "b" * 64)
    second = study.causal(method="dml", label=label.name, supersedes=first.hash).run()

    assert second.hash != first.hash
    assert CausalResult.one(study, label=label.name).hash == second.hash


def test_the_declaration_stays_out_of_the_identity(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 一次运行即使替代了另一次运行，其自身标识也必须与它所声称的一致。
    #
    # 如果把 `supersedes` 纳入规格，每个带有该声明的运行都会因此改变哈希值。于是，记录虽然替代了前驱，其标识却与笔记本计算出的标识不再一致。
    """A run that retires another must still be the run it says it is.

    If `supersedes` reached the spec it would change the hash of every run that carries
    one, so the row would supersede its predecessor and then not be the identity the
    notebook computed.
    """
    from tests.test_causal_adapter import _causal_fixture

    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    _refit_under_a_changed_causal_module(monkeypatch, "a" * 64)
    plain = study.causal(method="dml", label=label.name).resolve()
    declaring = study.causal(method="dml", label=label.name, supersedes="c" * 12).resolve()

    assert declaring.identity == plain.identity
    assert "supersedes" not in declaring.spec


def test_the_repair_lands_even_though_the_fit_is_served_from_cache(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 已有记录的端到端恢复路径。
    #
    # 如果注册表中有两个标识，都没有声明替代关系，可以重新执行较新的运行，并用 SUPERSEDES_CAUSAL 指明较旧的标识，以修复注册表。这样会得到相同的 causal_hash，因此 `run_resolved_causal_request` 会直接从缓存返回结果，不会执行登记写入。此前，声明就在这里被悄悄丢弃，笔记本虽然报告成功，标签却仍然无法解析。
    """The recovery path for the rows that already exist, end to end.

    A registry holding two undeclared identities is repaired by re-running the newer
    one with SUPERSEDES_CAUSAL naming the older. That reproduces the same causal_hash,
    so `run_resolved_causal_request` serves it from cache and never reaches the
    registering write - and before this the declaration was dropped there in silence,
    leaving the label unresolvable while the notebook reported success.
    """
    from tests.test_causal_adapter import _causal_fixture

    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    _refit_under_a_changed_causal_module(monkeypatch, "a" * 64)
    first = study.causal(method="dml", label=label.name).run()
    _refit_under_a_changed_causal_module(monkeypatch, "b" * 64)
    second = study.causal(method="dml", label=label.name, supersedes=first.hash).run()

    # 断开两者的替代关系，复现 cme_futures 所处的状态：有两个标识，却没有替代链。
    db_path = study.root / "run_log" / "registry.db"
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE causal_runs SET supersedes_hash = NULL")
    with pytest.raises(ValueError, match="resolved to 2 identities"):
        CausalResult.one(study, label=label.name)

    # 按文档所述进行修复，这会重新计算一个已经存储的标识。
    repaired = study.causal(method="dml", label=label.name, supersedes=first.hash).run()

    assert repaired.hash == second.hash
    assert CausalResult.one(study, label=label.name).hash == second.hash


def test_re_registering_an_unchanged_declaration_is_accepted(tmp_path) -> None:
    # 中文说明
    # 接入替代机制的笔记本在第二次运行时必须保持幂等。
    #
    # 一旦 `causal_second` 声明替代 `causal_first`，这条来自后继的替代关系就使前驱不再是当前标识。因此，如果根据当前标识集合再次校验同一声明，就会得到“不是当前标识……当前标识：无”的提示。声明没有变化，无须重新校验。
    """A wired notebook has to be idempotent on its second run.

    Once `causal_second` declares it retires `causal_first`, that predecessor is no
    longer current - its own successor's edge retired it - so validating the same
    declaration against the current set reads as "not a current identity ... Current:
    none". The declaration is unchanged, so nothing about it needs re-checking.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")

    _register(case_dir, "causal_second", effect=-0.03, supersedes="causal_first")

    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_second"


def test_retiring_one_of_several_is_refused(tmp_path) -> None:
    # 中文说明
    # 一列只能存一条替代关系，因此一条声明只能使一条记录失效。
    #
    # 如果还有另一条记录有效时也接受声明，写入就会成功，但标签仍和之前一样无法解析。错误就会再次推迟到下游笔记本中才出现，而在写入时声明替代链正是为了防止这种情况。
    """One column holds one edge, so one declaration retires one row.

    Accepting it while another stays current would let the write succeed and leave the
    label exactly as unresolvable as before - the failure moves back to the downstream
    notebook, which is what declaring the chain at the write is here to prevent.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO causal_runs (causal_hash, label, spec_json, created_at) "
            "VALUES ('causal_other', ?, ?, 'now')",
            (LABEL, SPEC),
        )

    with pytest.raises(ValueError, match="would still be current"):
        _register(case_dir, "causal_third", effect=-0.04, supersedes="causal_first")

    # 按从旧到新的顺序连成替代链后，就能在同一个注册表中解析出唯一标识。对于已经存在且不得重新拟合的记录，使用 `declare_causal_supersedes` 写入替代关系以完成修复。
    declare_causal_supersedes(
        "test_case",
        "causal_other",
        supersedes_hash="causal_first",
        label=LABEL,
        case_dir=case_dir,
    )
    _register(case_dir, "causal_third", effect=-0.04, supersedes="causal_other")
    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_third"


def test_three_stranded_identities_can_be_chained_back_to_one(tmp_path) -> None:
    # 中文说明
    # 实际遇到的注册表状态及其修复方法。
    #
    # 如果要求每次声明后都恰好只剩一个当前标识，修复在这里就会陷入僵局：有三条有效记录时，给中间的记录声明前驱会因最新记录仍然有效而被拒绝；给最新记录声明前驱，又会因中间的记录仍然有效而被拒绝。因此，修复步骤，也就是为已有记录补充声明，可以先减少有效记录数，不必一步完成修复；新拟合则不允许这样做。
    """The state a registry is actually found in, and the way out of it.

    Requiring every declaration to leave exactly one current deadlocks here: with three
    live rows, chaining the middle one is refused because the newest is still current,
    and chaining the newest is refused because the middle still is. So a repair step -
    a declaration on a row that already exists - is allowed to reduce the count without
    finishing, while a new fit is not.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_a")
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        for name in ("causal_b", "causal_c"):
            db.execute(
                "INSERT INTO causal_runs (causal_hash, label, spec_json, created_at) "
                "VALUES (?, ?, ?, 'now')",
                (name, LABEL, SPEC),
            )
    with pytest.raises(ValueError, match="resolved to 3 identities"):
        CausalResult.one(_study(case_dir), label=LABEL)

    for newer, older in (("causal_b", "causal_a"), ("causal_c", "causal_b")):
        declare_causal_supersedes(
            "test_case", newer, supersedes_hash=older, label=LABEL, case_dir=case_dir
        )

    assert CausalResult.one(_study(case_dir), label=LABEL).hash == "causal_c"


def test_a_new_fit_into_a_broken_registry_is_still_refused(tmp_path) -> None:
    # 中文说明
    # 先修复，再拟合。登记新标识时，必须确保登记后的状态有效。
    """Repair first, then fit. A new identity owns the state it leaves behind."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_a")
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO causal_runs (causal_hash, label, spec_json, created_at) "
            "VALUES ('causal_b', ?, ?, 'now')",
            (LABEL, SPEC),
        )

    with pytest.raises(ValueError, match="would still be current"):
        _register(case_dir, "causal_new", effect=-0.05, supersedes="causal_a")


def test_declaring_a_predecessor_for_a_hash_no_row_carries_is_refused(tmp_path) -> None:
    # 中文说明
    # 修复时要根据报错信息手动输入哈希值，因此输错时绝不能报告成功。
    #
    # `_enforce_causal_supersedes` 会对照当前标识集合校验前驱，却不检查 `causal_hash` 本身是否存在。因此，在加入这项检查之前，UPDATE 即使没有匹配到任何记录，也会提交，函数随后返回 None。作者看到的是成功，标签却仍然解析出两个标识。
    """The repair is typed by hand from an error message, so a typo must not report success.

    `_enforce_causal_supersedes` validates the predecessor against the current set and
    never that `causal_hash` itself exists, so before this check the UPDATE matched zero
    rows, committed, and returned None - the author saw success and the label still
    resolved to two identities.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")

    with pytest.raises(ValueError, match="nothing to declare a predecessor for"):
        declare_causal_supersedes(
            "test_case",
            "deadbeefdeadbeef",  # 没有记录使用这个哈希值
            supersedes_hash="causal_first",
            label=LABEL,
            case_dir=case_dir,
        )

    # 注册表也未发生变化，因为请求在执行 UPDATE 之前就被拒绝了。
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        stored = db.execute("SELECT causal_hash, supersedes_hash FROM causal_runs").fetchall()
    assert stored == [("causal_first", None)]


def test_a_conflicting_declaration_is_refused_on_the_register_path_too(tmp_path) -> None:
    # 中文说明
    # 一列只能存一条替代关系，因此两条路径必须以同样的方式处理相互矛盾的声明。
    #
    # INSERT 使用 COALESCE，它会保留已存储的值，悄悄丢弃新值，而 `declare_causal_supersedes` 在同样的情况下会抛出异常。矛盾是否会被报告，过去取决于作者碰巧调用了哪个函数。
    """One column holds one edge, so both paths must answer a contradiction the same way.

    The INSERT uses COALESCE, which keeps the stored value and drops the new one without
    a word, while `declare_causal_supersedes` raises for the same case. Which function
    the author happened to call decided whether the contradiction was reported.
    """
    case_dir = tmp_path / "test_case"
    _register(case_dir, "causal_first")
    _register(case_dir, "causal_second", supersedes="causal_first")

    with pytest.raises(ValueError, match="cannot also supersede"):
        _register(case_dir, "causal_second", supersedes="causal_other")

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        stored = dict(db.execute("SELECT causal_hash, supersedes_hash FROM causal_runs"))
    assert stored == {"causal_first": None, "causal_second": "causal_first"}
