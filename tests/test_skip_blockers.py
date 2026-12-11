# 中文说明
# 检查各项跳过理由，避免未经核实的理由一直被视为成立。
#
# ``tests/skip_blockers.py`` 说明了为何需要这套机制。这些测试负责约束跳过声明：
# 一旦条件失效，测试就会失败，而不只是发出警告，因为这意味着笔记本已经可以运行，
# 跳过它反而掩盖了这一事实。
"""Guard the skips so a reason cannot stay true by never being asked.

``tests/skip_blockers.py`` says why this exists. These tests are the half that makes a
declaration cost something: a condition that has expired is a failure, not a warning, because
it means the notebook could run and the skip is now hiding it.
"""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

import pytest
import yaml

from tests.pm_helpers import OVERRIDES_PATH
from tests.skip_blockers import (
    DECIDABLE_KINDS,
    UNDECIDABLE_KINDS,
    NotTheFixture,
    blocker_unmet_reason,
    declared_kind,
    honoured_skip_reason,
    is_ci_fixture,
    per_commit_tier,
    skip_declarations,
    unknown_keys,
)

# 之所以允许例外，是因为确有两类条件无法在运行过程中判定。
# 设置数量上限，是为了防止例外成为省事的选择：如果新的跳过项无法用可判定条件表达，
# 就必须替换一个现有的不可判定项，或者在一次提交中提高上限，
# 并在该提交中说明理由。
MAX_UNDECIDABLE = 16


def _overrides() -> dict:
    return yaml.safe_load(OVERRIDES_PATH.read_text()) or {}


def _skips() -> dict[str, dict]:
    return skip_declarations(_overrides())


def _decidable_skips() -> dict[str, dict]:
    # 中文说明
    # 仅包含当前进程确实能判断其条件是否成立的配置行。
    #
    # 如果对每一行都参数化执行失效检查，两类不可判定的条件就会被报告为跳过。
    # `test-unit-data` 将跳过视为失败，正是因为一个什么都没运行的作业也能通过。
    # 不可判定的配置行由下面两个测试检查。
    """The rows whose condition this process can actually evaluate.

    Parametrising the expiry check over every row instead would report the two undecidable
    kinds as skips, and `test-unit-data` treats a skip as a failure precisely because a job
    that runs nothing passes. The undecidable rows are inspected by the two tests below.
    """
    return {
        key: row
        for key, row in _skips().items()
        if declared_kind(row["skip_blocker"]) in DECIDABLE_KINDS
    }


def test_every_skip_declares_a_blocker():
    # 中文说明
    # 这套机制就是为了杜绝未声明条件就跳过测试的情形。
    """A skip with no declared condition is the state this mechanism exists to end."""
    undeclared = sorted(key for key, row in _skips().items() if not row.get("skip_blocker"))
    assert not undeclared, (
        "these rows are skipped with nothing checking the reason: "
        + ", ".join(undeclared)
        + ". Add a skip_blocker naming the condition the reason rests on."
    )


@pytest.mark.parametrize("key", sorted(_skips()))
def test_declaration_is_well_formed(key):
    declaration = _skips()[key]["skip_blocker"]
    assert isinstance(declaration, dict), f"{key}: skip_blocker must be a mapping"
    kind = declared_kind(declaration)
    assert not unknown_keys(declaration, kind), (
        f"{key}: skip_blocker carries keys beside {kind}: {unknown_keys(declaration, kind)}"
    )
    if kind == "fixture_shortfall":
        spec = declaration[kind]
        assert spec.get("note"), f"{key}: fixture_shortfall.note must say what falls short"
        verified = spec.get("verified")
        assert verified, (
            f"{key}: fixture_shortfall.verified must carry the date the reason was last "
            "confirmed by running the notebook"
        )
        if not isinstance(verified, date):
            verified = date.fromisoformat(str(verified))
        assert verified <= date.today(), f"{key}: fixture_shortfall.verified is in the future"


def test_external_blockers_are_off_the_per_commit_tier():
    # 中文说明
    # 没有可判定的检查能够验证 ``external`` 条件，因此这类条目不得列入每次提交都运行的测试套件。
    #
    # 在每次提交的测试中，以无法验证的理由跳过某一行，正是这套机制要防止的无声排除。
    # 在每周运行或按需运行的层级中，专用工作流要么有相应服务可用，
    # 要么明确标明该服务缺失。
    """Nothing decidable checks an ``external``, so it may not sit in the per-commit suite.

    A per-commit row skipped on an unverifiable reason is exactly the silent exclusion this
    mechanism is about. On a weekly or on-demand tier the dedicated workflow is where the
    service is either present or explicitly absent.
    """
    offenders = sorted(
        key
        for key, row in _skips().items()
        if declared_kind(row["skip_blocker"]) == "external" and per_commit_tier(row)
    )
    assert not offenders, (
        "external blockers must declare a tier other than per_commit: " + ", ".join(offenders)
    )


def test_undecidable_blockers_stay_a_minority():
    kinds = [declared_kind(row["skip_blocker"]) for row in _skips().values()]
    undecidable = [kind for kind in kinds if kind in UNDECIDABLE_KINDS]
    assert len(undecidable) <= MAX_UNDECIDABLE, (
        f"{len(undecidable)} of {len(kinds)} skips rest on a condition nothing can check. "
        "Express the new one as a decidable condition or say in the commit why it cannot be."
    )


@pytest.mark.parametrize("key", sorted(_decidable_skips()))
def test_declaration_has_not_outlived_its_reason(key, populated_data_dir, seeded_output_dir):
    # 中文说明
    # 跳过所依据的条件仍然成立。
    #
    # 当测试夹具或注册表补齐了跳过理由所指的缺失项时，此测试就会失败，
    # 提示应删除跳过项或改写理由。随后，笔记本自身的测试即可运行，
    # 无需其他改动。
    #
    # 这里刻意不捕获 ``UndecidableHere``。若没有测试夹具，``populated_data_dir`` 早已跳过整个文件，
    # 因此执行到这个异常就意味着夹具存在，但初始化时没有生成注册表。
    # 这说明检查所依赖的基准已悄然失效，应明确报错，
    # 不能再以跳过处理。
    #
    # 唯一的例外是 ``NotTheFixture``，它表示另一种情形：机器上存放的是夹具以外的数据集，
    # 因此无从判断夹具是否包含相关数据。
    # 在会检出夹具的 `test-unit-data` 中，这种跳过会导致作业失败，
    # 因此一旦判别器无法再识别夹具，测试就不会悄然通过。
    """The condition the skip rests on still holds.

    When the fixture or the registry grows what the reason says is missing, this fails, which
    is the signal to delete the skip or rewrite the reason. The notebook's own test then runs
    with no other edit.

    ``UndecidableHere`` is deliberately not caught. ``populated_data_dir`` has already skipped
    the whole file when there is no fixture, so reaching it means the fixture is present and
    the seeding produced no registry - a silent failure of the thing this check measures
    against, which should be loud rather than another skip.

    ``NotTheFixture`` is the one exception, and it is not that state: the machine holds a
    dataset that is not the fixture, so it cannot answer what the fixture ships either way.
    In `test-unit-data`, where the fixture is checked out, this skip is a job failure, so a
    discriminator that stopped recognising the fixture cannot pass quietly.
    """
    declaration = _decidable_skips()[key]["skip_blocker"]
    try:
        reason = blocker_unmet_reason(declaration)
    except NotTheFixture as why:
        pytest.skip(f"{key}: {why}")
    assert reason is not None, (
        f"{key}: the condition this skip rests on no longer holds. Un-skip the notebook and "
        "run it: either the skip goes, or skip_reason and skip_blocker are rewritten to what "
        "blocks it now."
    )


# --- 判定器能报告条件已失效，这正是上面的检查值得运行的原因 --


@pytest.mark.parametrize(
    "declaration,still_blocked",
    [
        ({"absent_fixture_path": "no/such/fixture/file.parquet"}, True),
        ({"absent_fixture_path": "etfs/market/etf_universe.parquet"}, False),
        ({"absent_fixture_path": "equities/market/microstructure/iex/deep/*.pcap.gz"}, True),
        ({"absent_fixture_path": "etfs/market/*.parquet"}, False),
    ],
)
def test_fixture_path_evaluator_reports_both_outcomes(
    declaration, still_blocked, populated_data_dir
):
    # 中文说明
    # 如果检查器只能回答“仍受阻”，每条已经失效的声明都会通过检查。
    #
    # 预期仍受阻的用例指定了实际的夹具路径，因此断言针对的是夹具，
    # 与当前机器上碰巧存有哪些数据无关。维护者的工作站上存有 IEX 抓包文件，
    # 而该用例当时的断言与运行时实际看到的情况正好相反。
    """A checker that can only say "still blocked" would pass on every stale declaration.

    The blocked half names a real fixture path, so it is a claim about the fixture and not
    about whatever this machine happens to hold: on the maintainer's workstation the IEX
    captures are present and the case asserted the opposite of what the run could see.
    """
    try:
        assert (blocker_unmet_reason(declaration) is not None) is still_blocked
    except NotTheFixture as why:
        pytest.skip(str(why))


@pytest.mark.parametrize(
    "declaration,still_blocked",
    [
        # 夹具注册表只包含用于线性验证的候选总体，因此可以直接用它对照检验存在和缺失两种情形，
        # 无需另建注册表。
        ({"absent_population": {"of": "sp500_options", "names": ["no-such-population-v1"]}}, True),
        (
            {
                "absent_population": {
                    "of": "sp500_options",
                    "names": ["sp500-options-linear-validation-v1"],
                }
            },
            False,
        ),
        (
            {"absent_candidate_set": {"of": "sp500_options", "names": ["no-such-candidate-set"]}},
            True,
        ),
    ],
)
def test_registry_evaluators_report_both_outcomes(
    declaration, still_blocked, populated_data_dir, seeded_output_dir
):
    assert (blocker_unmet_reason(declaration) is not None) is still_blocked


def test_no_canonical_selection_reports_an_expiry_when_the_resolver_returns(
    monkeypatch, populated_data_dir, seeded_output_dir
):
    # 中文说明
    # 测试夹具目前无法触及这个分支。这里专门执行它，以免它成为死代码。
    #
    # 夹具注册表中的每个案例研究都无法选出候选项，因此对于这种条件，
    # 上面的声明都不会走到“条件已失效”的分支。让解析器返回结果，
    # 就模拟了夹具将来包含可选候选项时的情形。只有这样，才能验证判定器确实会报告条件失效。
    """The branch the fixture cannot reach today, exercised so it is not dead code.

    Every case study in the fixture registry refuses, so nothing in the declarations above
    ever runs the "condition has expired" path for this kind. A resolver that returns is what
    the fixture will look like once it carries a selectable candidate, and this is the only
    way to see that the evaluator reports it rather than staying quiet.
    """
    from case_studies.utils import strategy_analysis

    monkeypatch.setattr(
        strategy_analysis, "resolve_canonical_rank1_lineage", lambda *a, **k: {"rank1": "present"}
    )
    assert blocker_unmet_reason({"no_canonical_selection": {"of": "etfs"}}) is None


def test_a_declaration_naming_two_kinds_is_rejected():
    with pytest.raises(ValueError, match="exactly one"):
        declared_kind({"external": "x", "absent_fixture_path": "a/b.parquet"})


def test_a_declaration_naming_no_kind_is_rejected():
    with pytest.raises(ValueError, match="exactly one"):
        declared_kind({"reason": "because"})


def test_every_decidable_kind_is_exercised_by_the_declarations():
    # 中文说明
    # 如果没有任何声明使用某种条件类型，就没有任何测试能证明它在真实数据上有效。
    """A kind nothing declares is a kind nothing proves works on real data."""
    declared = {declared_kind(row["skip_blocker"]) for row in _skips().values()}
    unused = sorted(set(DECIDABLE_KINDS) - declared)
    assert not unused, (
        "these kinds are implemented but no row declares one, so nothing exercises them "
        f"against the fixture: {', '.join(unused)}"
    )


def _run_docker_runner(monkeypatch, overrides, tmp_path):
    # 中文说明
    # 用一条声明运行 ``test_docker_notebook``，并报告实际执行情况。
    #
    # 返回 ``("skipped", reason)`` 或 ``("executed", None)``。这里用哨兵函数替代 ``run_notebook``，
    # 这样一旦出现回归，测试就能报告问题，而不会在单元测试套件中实际执行笔记本。
    # 在调用该函数之前，运行器的每一步判断都沿用真实逻辑。
    """Drive ``test_docker_notebook`` with one declaration and report what it did.

    Returns ``("skipped", reason)`` or ``("executed", None)``. ``run_notebook`` is replaced by
    a sentinel so a regression reports itself instead of executing a notebook inside the unit
    suite; every decision the runner makes before that point is the real one.
    """
    from tests import test_docker_notebooks as runner

    monkeypatch.setattr(runner, "get_overrides", lambda _: overrides)
    monkeypatch.setattr(runner, "get_tier", lambda _: runner.current_test_tier())
    executed = []
    monkeypatch.setattr(
        runner, "run_notebook", lambda **kwargs: executed.append(kwargs) or {"status": "ok"}
    )
    notebook = tmp_path / "15_causal_estimation" / "05_stand_in.py"
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text("# %%\n")
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    try:
        runner.test_docker_notebook(notebook, tmp_path, tmp_path)
    except pytest.skip.Exception as exc:
        # Skipped 继承自 BaseException，而非 Exception。如果在这里捕获 Exception，跳过异常就会逸出，
        # 导致当前测试本身被标记为跳过。这样一来，汇总结果看似通过，实际上却没有验证任何断言。
        # 这个辅助函数的初版正是如此。
        return "skipped", str(exc)
    return ("executed", None) if executed else ("returned without executing", None)


def test_the_docker_runner_honours_a_skip_whose_blocker_still_holds(monkeypatch, tmp_path):
    # 中文说明
    # 原先的缺陷是运行器忽略 ``skip``，仍然执行笔记本。
    #
    # ``15_causal_estimation/05_momentum_causal_trading`` 声明了 ``fixture_shortfall``，
    # 明确指出运行时会抛出哪个 ValueError，但 Docker 运行器依旧执行了该笔记本，并记录了这次失败。
    # 镜像提供了一个模块，却没有扩大夹具的数据窗口，因此阻塞条件从未解除，
    # 笔记本始终不具备运行条件。
    """The defect this replaced: the runner ignored ``skip`` and executed the notebook anyway.

    ``15_causal_estimation/05_momentum_causal_trading`` declared a ``fixture_shortfall`` naming
    the exact ValueError it raises, and the docker runner ran it regardless and collected that
    failure. An image supplies a module; it does not widen the fixture window, so there was
    never a cured condition here to run under.
    """
    outcome, reason = _run_docker_runner(
        monkeypatch,
        {
            "skip": True,
            "skip_reason": "Walk-forward CV needs more bars than the test-data window provides",
            "skip_blocker": {"fixture_shortfall": {"note": "...", "verified": "2026-09-11"}},
        },
        tmp_path,
    )
    assert outcome == "skipped", (
        "the docker runner executed a notebook whose blocker still holds; a skip it ignores "
        "is a declaration that costs nothing and a failure nobody can act on"
    )
    assert "more bars than the test-data window" in reason


def test_the_docker_runner_still_executes_once_the_blocker_expires(monkeypatch, tmp_path):
    # 中文说明
    # 反向用例：遵从跳过声明不能变成无条件跳过。
    #
    # 如果没有这个用例，即使彻底删除阻塞条件检查，或者直接遵从 ``skip``
    # 而不判断其条件是否仍然成立，上面的测试也会通过，
    # 同时所有 Docker 笔记本都会悄然被排除在 CI 之外。
    """The negative half: honouring a skip must not become skipping unconditionally.

    Without this, deleting the blocker check entirely - or honouring ``skip`` without asking
    whether its condition still holds - passes the test above while silently dropping every
    docker notebook from CI.
    """
    fixture_root = tmp_path / "fixture"
    (fixture_root / "futures").mkdir(parents=True)
    (fixture_root / "futures" / "continuous.parquet").touch()
    monkeypatch.setattr("tests.skip_blockers._fixture_root", lambda: fixture_root)

    outcome, _ = _run_docker_runner(
        monkeypatch,
        {
            "skip": True,
            "skip_reason": "the fixture carries no continuous futures",
            "skip_blocker": {"absent_fixture_path": "futures/continuous.parquet"},
        },
        tmp_path,
    )
    assert outcome == "executed", (
        "the blocker names a file the fixture now carries, so the skip has expired and the "
        "notebook must run again with no edit to overrides.yaml"
    )


# --- 以检出的仓库副本为基准验证判别器本身，避免依赖当前机器的状态 ---


def _checkout(path: Path, remote: str) -> Path:
    # 中文说明
    # 位于 *path* 的 Git 检出副本，以 *remote* 为 origin，包含 ``data/`` 目录树。
    """A git checkout at *path* with *remote* as origin, holding a ``data/`` tree."""
    data = path / "data"
    data.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "remote", "add", "origin", remote], check=True)
    return data


def test_the_fixture_checkout_is_recognised(tmp_path):
    # 中文说明
    # 涵盖 CI 使用的两种传输方式：`actions/checkout` 会将其中一种方式的地址写为 origin。
    """Both transports CI uses: `actions/checkout` writes one or the other as origin."""
    for remote in (
        "https://github.com/ml4t/third-edition-test-data",
        "git@github.com:ml4t/third-edition-test-data.git",
    ):
        data = _checkout(tmp_path / remote[-12:].replace("/", "_").replace(":", "_"), remote)
        assert is_ci_fixture(data), f"{remote} is the fixture and was not recognised"


def test_another_repository_and_a_plain_directory_are_not_the_fixture(tmp_path):
    # 中文说明
    # 如果没有这个反向用例，判别器即使始终返回 True，也不会被发现。
    """Without this half the discriminator could answer True and nothing would notice."""
    other = _checkout(
        tmp_path / "book", "git@github.com:stefan-jansen/machine-learning-for-trading.git"
    )
    assert not is_ci_fixture(other)

    plain = tmp_path / "loose" / "data"
    plain.mkdir(parents=True)
    assert not is_ci_fixture(plain)


def test_a_root_that_is_not_the_fixture_is_refused(monkeypatch, tmp_path):
    # 中文说明
    # 拒绝非夹具数据的逻辑必须位于 `_fixture_root` 中，删掉这段逻辑就会使本测试失败。
    #
    # 即使没有任何代码调用判别器，上面两个新增测试也都能通过。
    # 如果删掉抛出 `NotTheFixture` 的语句，失败的就是当前测试。
    """`_fixture_root` is where the refusal has to live, so delete it and this fails.

    Both new tests above pass against a discriminator nothing consults; this is the one
    that fails when the `NotTheFixture` raise goes.
    """
    from tests import skip_blockers

    root = tmp_path / "full-dataset" / "data"
    root.mkdir(parents=True)
    monkeypatch.setattr("tests.conftest._resolve_data_path", lambda: root)

    with pytest.raises(NotTheFixture, match="third-edition-test-data"):
        skip_blockers._fixture_root()


def test_no_data_root_at_all_is_still_the_other_undecidable(monkeypatch):
    # 中文说明
    # “没有可供检查的数据”和“数据来自另一个数据集”是两种不同的状态。
    """ "Nothing to measure" and "a different dataset" are separate states."""
    from tests import skip_blockers

    monkeypatch.setattr("tests.conftest._resolve_data_path", lambda: None)
    assert skip_blockers._fixture_root() is None


def test_a_skip_is_honoured_on_a_machine_holding_the_file(monkeypatch, tmp_path):
    # 中文说明
    # 工作站上的情形：本机有这个文件，但据此无法判断夹具中是否也有。
    #
    # 完整数据集包含三条现行声明所涉及的原始抓包文件。以它为基准检查时，这三项跳过都被判为失效，
    # 读者也因此被提示恢复运行那些会导致 CI 失败的笔记本。
    # 所以，当数据根目录不属于夹具时，必须保留原有的跳过项。
    """The workstation case: the file is here, and that says nothing about the fixture.

    The full dataset carries the raw captures three live declarations rest on. Measuring
    against it retired their skips and told the reader to un-skip notebooks that red CI,
    so a root that is not the fixture has to leave the skip standing.
    """
    root = tmp_path / "full-dataset" / "data"
    (root / "equities" / "market" / "microstructure" / "iex" / "deep").mkdir(parents=True)
    (root / "equities/market/microstructure/iex/deep/20180908_IEXTP1_DEEP1.0.pcap.gz").touch()
    monkeypatch.setattr("tests.conftest._resolve_data_path", lambda: root)

    reason = honoured_skip_reason(
        {
            "skip": True,
            "skip_reason": "the fixture ships only the already-parsed output",
            "skip_blocker": {
                "absent_fixture_path": "equities/market/microstructure/iex/deep/*.pcap.gz"
            },
        }
    )
    assert reason == "the fixture ships only the already-parsed output"


def test_the_same_skip_expires_against_a_fixture_that_grew_the_file(monkeypatch, tmp_path):
    # 中文说明
    # 拒绝非夹具数据也不能掩盖条件确实失效的情况：在夹具的检出副本中检查时，必须报告条件失效。
    #
    # 如果没有这个用例，即使无条件遵从跳过声明，上面的测试也会通过。
    """And the refusal must not swallow a real expiry: inside a fixture checkout it reports.

    Without this half, honouring the skip unconditionally would pass the test above.
    """
    root = _checkout(tmp_path / "fixture", "git@github.com:ml4t/third-edition-test-data.git")
    (root / "equities" / "market" / "microstructure" / "iex" / "deep").mkdir(parents=True)
    (root / "equities/market/microstructure/iex/deep/20180908_IEXTP1_DEEP1.0.pcap.gz").touch()
    monkeypatch.setattr("tests.conftest._resolve_data_path", lambda: root)

    assert (
        honoured_skip_reason(
            {
                "skip": True,
                "skip_reason": "the fixture ships only the already-parsed output",
                "skip_blocker": {
                    "absent_fixture_path": "equities/market/microstructure/iex/deep/*.pcap.gz"
                },
            }
        )
        is None
    )
