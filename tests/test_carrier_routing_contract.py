# 中文说明
# 策略载体路由的回归测试：由案例负责人控制路由，发生故障时拒绝继续。
"""Regression tests for owner-controlled, fail-closed carrier routing."""

from __future__ import annotations

import ast
import re
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils import carrier_pins, strategy_analysis
from case_studies.utils.carrier_pins import (
    CARRIER_PINS,
    carrier_config_name,
    filter_to_carrier_config,
    prioritize_carrier_hash,
)
from case_studies.utils.cohort_reporting import cohort_metric_attribution, reportable_pbo

# 如果契约测试读取真实案例研究锁定的哈希前缀，测到的就是该案例的配置，
# 而非契约本身。负责人一旦更改锁定值，测试就会失败。
# 因此，这些测试使用自己的临时注册库，并为它设置自己的锁定值。
FIXTURE_CASE_STUDY = "fixture_case_study"
FIXTURE_PIN = "abcdef012345"


@pytest.fixture
def pinned_case_study(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setitem(CARRIER_PINS, FIXTURE_CASE_STUDY, FIXTURE_PIN)
    carrier_pins._carrier_config_name.cache_clear()
    yield FIXTURE_CASE_STUDY
    carrier_pins._carrier_config_name.cache_clear()


def _pin_db(path: Path, *, backtest_hash: str = f"{FIXTURE_PIN}_suffix") -> None:
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, config_name TEXT);
            CREATE TABLE prediction_sets (prediction_hash TEXT PRIMARY KEY, training_hash TEXT);
            CREATE TABLE backtest_runs (backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT);
            INSERT INTO training_runs VALUES ('train_us', 'owner_config');
            INSERT INTO prediction_sets VALUES ('pred_us', 'train_us');
            """
        )
        db.execute("INSERT INTO backtest_runs VALUES (?, 'pred_us')", (backtest_hash,))


def _resolver_db(path: Path, *, backtest_hash: str) -> None:
    # 中文说明
    # 一个包含一次可用回测的注册库，文档规定的规则可以从中选出这次回测。
    #
    # `resolve_canonical_rank1_lineage` 要读取的数据一应俱全，也都已填入，
    # 因此，如果它返回空结果，原因只可能是锁定值。
    """A registry the documented rule can select from, carrying one usable backtest.

    Everything `resolve_canonical_rank1_lineage` reads is present and populated, so
    the only reason it can come back empty is the pin.
    """
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, config_name TEXT, family TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT, spec_json TEXT
            );
            CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, sharpe REAL);
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_n_days REAL
            );
            INSERT INTO training_runs VALUES ('train_us', 'owner_config', 'gbm', 'fwd_ret_1m', NULL);
            INSERT INTO prediction_sets VALUES ('pred_us', 'train_us', 'validation');
            INSERT INTO fold_metrics (prediction_hash, ic) VALUES ('pred_us', 0.02);
            INSERT INTO prediction_metrics VALUES ('pred_us', 0.02, 250);
            """
        )
        db.execute(
            "INSERT INTO backtest_runs VALUES (?, 'pred_us', 'signal', '{\"strategy\": {}}')",
            (backtest_hash,),
        )
        db.execute("INSERT INTO backtest_metrics VALUES (?, 1.5)", (backtest_hash,))


def test_carrier_pins_are_single_sourced_and_well_formed() -> None:
    assert strategy_analysis.CARRIER_PINS is CARRIER_PINS
    # 如果只断言锁定值等于它自己的字面量，那么无论解析结果如何，测试都会通过。
    # 正因如此，`us_firm_characteristics` 的锁定值在重建后的注册库中匹配不到任何记录，
    # 本文件中的测试却始终通过。锁定值必须是小写十六进制前缀，
    # 长度足以唯一标识一次回测。它是否仍能解析出回测，
    # 下面会用注册库来检验。
    # 文档明确说明，空映射是正常状态：没有对应条目的案例研究按规则选择，
    # 因此不能断言映射非空。删除映射会破坏的是查找功能，
    # 下面会通过实际查找来检验这一点。
    for case_study, pin in CARRIER_PINS.items():
        assert case_study and case_study.strip() == case_study
        assert re.fullmatch(r"[0-9a-f]{8,}", pin), (
            f"carrier pin for {case_study} is {pin!r}; expected a lowercase hex "
            "backtest-hash prefix of at least eight characters"
        )

    repo = Path(__file__).parents[1]
    for relative in ("20_strategy_synthesis/01_aggregate_synthesis.py",):
        tree = ast.parse((repo / relative).read_text())
        assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(target, ast.Name) and target.id == "CARRIER_PINS"
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            )
        ]
        assert assignments == []


def test_the_carrier_restriction_has_no_second_implementation() -> None:
    # 中文说明
    # 规则只有一套；在不应用规则的地方，也不应有看似在应用规则的代码。
    #
    # `_apply_carrier_pin` 曾以不同的函数签名定义了两次：
    # `20_strategy_synthesis/01_aggregate_synthesis.py` 中的版本查找映射，
    # `case_studies/utils/paired_metrics.py` 中的版本接收谓词参数。两套逻辑后来都无法触达：映射
    # 始终为空，也没有任何调用方传入谓词。同一条规则有两套失效的实现，
    # 结果在整次注册库重建期间，按配置名称选择的那个副本一直选中
    # `us_firm_characteristics` 表现最差的高级配置，
    # 而该案例研究的每个笔记本报告的都是表现最好的配置。
    #
    # 如果负责人确实锁定了策略载体，实际生效的是
    # `carrier_pins.carrier_config_name`。它在注册库中解析锁定值，
    # 如果没有匹配项就抛出异常。本文件的其他测试会验证这个行为。
    # 这里检查的是别处是否又出现了第二套实现。
    #
    # 通过解析源码来读取：`01_aggregate_synthesis.py` 是一个笔记本，导入它就会执行它。
    """One rule, and where it is not applied, no machinery pretending to apply it.

    `_apply_carrier_pin` was defined twice with different signatures - a mapping lookup in
    `20_strategy_synthesis/01_aggregate_synthesis.py` and a predicate argument in
    `case_studies/utils/paired_metrics.py` - and both had become unreachable: the mapping
    was permanently empty and no caller anywhere supplied the predicate. Two dead
    implementations of one rule is how the config-name copy came to select
    `us_firm_characteristics`' weakest advanced configuration for a whole registry rebuild
    while every notebook inside that case study reported its best.

    Where an owner does pin a carrier, the live mechanism is
    `carrier_pins.carrier_config_name`, which resolves the pin against the registry and
    raises when it matches nothing - checked behaviourally elsewhere in this file. What is
    checked here is that nothing has grown a second one beside it.

    Read by parsing: `01_aggregate_synthesis.py` is a notebook, and importing one runs it.
    """
    repo = Path(__file__).parents[1]
    for relative in (
        "20_strategy_synthesis/01_aggregate_synthesis.py",
        "case_studies/utils/paired_metrics.py",
    ):
        tree = ast.parse((repo / relative).read_text())
        defined = sorted(
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and "carrier_pin" in node.name
        )
        assert defined == [], (
            f"{relative} defines {defined}; the carrier restriction has one implementation, "
            "in case_studies/utils/carrier_pins.py, and a second copy is what drifted"
        )


def test_the_selection_restrictions_are_declared_once() -> None:
    # 中文说明
    # 每项选择限制在整个源码树中只声明一次。
    #
    # `case_studies/utils/strategy_analysis.py` 和已停用的
    # `20_strategy_synthesis/holdout.py` 以前都分别声明了 `LABEL_RESTRICTIONS` 和
    # `UNIVERSE_RESTRICTIONS`，只留下一条“保持两处同步”的注释，而这里本该有机制来保证同步。
    # 注释无法保证同步：相邻目录用过同样的做法，
    # `_CARRIER_PIN_PREDICATES` 在一条“保持同步”的注释下手工复制了策略载体的选择结果，
    # 整次注册库重建期间两处都不一致，却没有任何检查失败。
    #
    # 先前的检查只读取点名的两个文件。`holdout.py` 现已删除，
    # 因此改为检查每个模块。这才是原本就需要保证的性质：
    # 无论副本出现在哪里，都会导致案例研究声明了某项限制，留出集上的选择过程
    # 却没有读取它。预先指定副本可能出现的文件，只是在猜测它的位置。
    #
    # 通过解析源码而非导入模块来读取，因为要检查的是源码层面的区别：
    # 模块究竟是声明了这个名称，还是导入了它。模块一经导入，就无法据此区分两者。
    # 此外，导入 `01_aggregate_synthesis.py` 还会执行一个笔记本。
    """One declaration of each selection restriction in the whole tree.

    `case_studies/utils/strategy_analysis.py` and the retired
    `20_strategy_synthesis/holdout.py` each used to declare `LABEL_RESTRICTIONS` and
    `UNIVERSE_RESTRICTIONS`, under a "keep these in sync" comment where a mechanism should
    be. A comment is not a mechanism: the same arrangement one directory over -
    `_CARRIER_PIN_PREDICATES` hand-copying a carrier choice under a "keep in sync" note -
    had been out of sync across a whole registry rebuild with nothing failing.

    That earlier check read the two named files. `holdout.py` is deleted, so the question
    is asked of every module instead, which is the property that was wanted all along: a
    second copy anywhere is a restriction a case study declares and the holdout selection
    does not read, and naming the file it may appear in is guessing where.

    Read by parsing rather than by importing, because the property is a source-level one -
    whether a module DECLARES the name or imports it - and an imported module cannot tell
    those apart. Importing `01_aggregate_synthesis.py` would also run a notebook.
    """
    repo = Path(__file__).parents[1]
    sources = sorted(
        path
        for root in ("case_studies", "20_strategy_synthesis", "utils", "tests")
        for path in (repo / root).rglob("*.py")
    )
    assert sources, "found no modules to read; the search roots are wrong"

    for name in ("LABEL_RESTRICTIONS", "UNIVERSE_RESTRICTIONS"):
        declaring = [
            path.relative_to(repo).as_posix()
            for path in sources
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(target, ast.Name) and target.id == name
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            )
        ]
        assert declaring == ["case_studies/utils/strategy_analysis.py"], (
            f"{name} is declared in {declaring}. One declaration, in "
            "case_studies/utils/strategy_analysis.py, imported everywhere else - a second "
            "copy is a restriction a case study declares and the selection that spends its "
            "holdout does not read."
        )


def test_owner_pin_resolves_without_copying_config_name(
    tmp_path: Path, pinned_case_study: str
) -> None:
    db_path = tmp_path / "registry.db"
    _pin_db(db_path)
    assert carrier_config_name(pinned_case_study, db_path) == "owner_config"
    candidates = pl.DataFrame({"config_name": ["other", "owner_config"], "sharpe": [3.0, 2.9]})
    result = filter_to_carrier_config(
        candidates,
        pinned_case_study,
        db_path=db_path,
    )
    assert result["config_name"].to_list() == ["owner_config"]


def test_a_pin_that_matches_no_backtest_is_named_as_the_cause(
    tmp_path: Path, pinned_case_study: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 锁定值失效时，错误消息必须明确说明，以免被误读为标签限制问题。
    #
    # 下面的注册库中有一次验证集回测，按文档规定的规则本可正常选中；
    # 唯一的问题是锁定值所指的哈希值并不在注册库中。
    # 加入这项检查之前，解析器报告的是“没有验证集排名第 1 的
    # 候选项 ... (label_filter=None)”，引导读者去排查
    # LABEL_RESTRICTIONS，而这个映射与问题毫无关系。
    """A stale pin must say so, rather than read as a label-restriction problem.

    The registry below holds a validation backtest that the documented rule would
    select happily; the only thing wrong with it is that the pin names a hash it
    does not carry. Before this check the resolver reported "No validation rank-1
    candidate ... (label_filter=None)", which sends the reader to
    LABEL_RESTRICTIONS - a mapping that had nothing to do with it.
    """
    case_dir = tmp_path / pinned_case_study
    (case_dir / "run_log").mkdir(parents=True)
    db_path = case_dir / "run_log" / "registry.db"
    _resolver_db(db_path, backtest_hash="0123456789ab_not_the_pin")
    monkeypatch.setattr(
        "utils.paths.get_case_study_dir", lambda case_study, **_: tmp_path / case_study
    )

    with pytest.raises(RuntimeError, match=f"Carrier pin {FIXTURE_PIN!r}"):
        strategy_analysis.resolve_canonical_rank1_lineage(pinned_case_study)


def test_the_lookup_reads_the_mapping_rather_than_a_copy(pinned_case_study: str) -> None:
    # 中文说明
    # 查找功能无法靠断言映射非空来检验，而删除映射会破坏这项功能。
    #
    # 只要没有负责人需要锁定策略载体，映射就是空的，所以从映射内容
    # 无法判断查找操作是否仍会读取它。写入一个条目再将其读回，就能验证这一点；
    # 一旦 `carrier_pin` 改从其他地方获取结果，
    # 测试就会失败。
    """What an empty mapping cannot be asserted against, and a deletion would break.

    The mapping is empty whenever no owner has a reason to pin, so its contents say
    nothing about whether the lookup still consults it. Installing an entry and
    reading it back does, and it fails the day `carrier_pin` starts answering from
    somewhere else.
    """
    assert carrier_pins.carrier_pin(pinned_case_study) == FIXTURE_PIN
    assert carrier_pins.carrier_pin("a_case_study_with_no_entry") is None


def test_carrier_application_fails_closed_after_filters_and_on_missing_schema(
    pinned_case_study: str,
) -> None:
    with pytest.raises(ValueError, match="absent after candidate filters"):
        prioritize_carrier_hash(
            pl.DataFrame({"backtest_hash": ["not-the-pin"], "ic_mean": [0.1]}),
            pinned_case_study,
        )
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="backtest_hash"):
        prioritize_carrier_hash(pl.DataFrame({"ic_mean": [0.1]}), pinned_case_study)


def test_an_unpinned_case_study_passes_its_candidates_through(pinned_case_study: str) -> None:
    # 中文说明
    # 映射为空时的执行路径，目前每个案例研究都走这条路径。
    #
    # 没有对应条目，就没有需要移到首位的记录，也没有因无法应用锁定值而必须报错的情形，
    # 因此原样返回数据框，即使数据框中没有
    # `backtest_hash` 列也一样。只有在必须应用锁定值时，缺少该列才是错误。
    """The empty-mapping path, which is now every case study's.

    Without an entry there is nothing to move first and nothing to fail closed on,
    so the frame is returned as it came - including the frame that has no
    `backtest_hash` column, which is only an error where a pin has to be applied.
    """
    candidates = pl.DataFrame({"backtest_hash": ["raw_max"], "ic_mean": [0.2]})
    assert prioritize_carrier_hash(candidates, "a_case_study_with_no_entry").equals(candidates)
    bare = pl.DataFrame({"ic_mean": [0.2]})
    assert prioritize_carrier_hash(bare, "a_case_study_with_no_entry").equals(bare)


def test_carrier_row_is_prioritized_only_after_surviving_filters(pinned_case_study: str) -> None:
    candidates = pl.DataFrame(
        {
            "backtest_hash": ["raw_max", f"{FIXTURE_PIN}_suffix"],
            "ic_mean": [0.2, 0.1],
        }
    )
    filtered = candidates.filter(pl.col("ic_mean") >= 0.1)
    result = prioritize_carrier_hash(filtered, pinned_case_study)
    assert result["backtest_hash"].to_list()[0] == f"{FIXTURE_PIN}_suffix"


def test_cohort_metrics_are_attributed_to_their_leader() -> None:
    attribution = cohort_metric_attribution({"leader_hash": "lasso_hash"}, "ridge_hash")
    assert attribution == {
        "leader_hash": "lasso_hash",
        "carrier_hash": "ridge_hash",
        "applies_to_carrier": False,
        "subject": "family cohort leader lasso_hash",
    }


def test_pbo_with_two_combinations_is_not_reportable() -> None:
    assert reportable_pbo(0.5, 2) == {
        "value": None,
        "status": "insufficient combinations (2 < 10)",
        "n_combinations": 2,
    }


def test_declared_canonical_universe_is_pinned() -> None:
    # 中文说明
    # 案例研究如果声明了基准投资范围，就必须把第 1 名的选择也限定在该范围内。
    #
    # ``backtest.sweep.universe_filter`` 指明案例研究在参数扫描中以哪个投资范围
    # 为基准。多处代码都遵循这项设置：``17_costs`` 只汇总使用该范围的运行记录，
    # ``20_strategy_analysis`` 据此重建派生表。真正决定案例研究报告什么结果的，
    # 是第 1 名的选择过程，而这个过程读取的是
    # ``UNIVERSE_RESTRICTIONS``。
    #
    # 这两项设置有意分开：案例研究可以在一个投资范围内做扫描，同时仍对全部结果排名。
    # 但是，如果已有声明而这里没有相应条目，这条排名限制就不会生效。
    # 声明该键的两个案例研究也都有意登记了完整投资范围的记录
    # （sp500_options 用于第 18 章的 HTM 成本级联分析，nasdaq100_microstructure 用于
    # 比较完整范围与筛选后的范围）。缺少范围锁定时，恰恰是这批记录会凭原始夏普比率
    # 混入第 1 名的选择。
    #
    # 直接读取每个 ``setup.yaml``，而不在这里手写清单，这样如果第十个案例研究
    # 也声明了该键却没有相应的排名限制，测试就会失败，不会让它悄然加入。
    """A case study that declares a canonical universe must also pin rank-1 to it.

    ``backtest.sweep.universe_filter`` says which universe a case study's sweep treats
    as canonical, and several readers honour it: ``17_costs`` pools only runs carrying
    it, ``20_strategy_analysis`` rebuilds derived tables off it. Rank-1 selection is the
    one that decides what the case study reports, and it reads
    ``UNIVERSE_RESTRICTIONS`` instead.

    The two are separate by design - a case study may sweep one universe and still rank
    across everything - but a declaration with no entry here is a rule nobody applies.
    Both case studies that declare the key also register full-universe rows on purpose
    (sp500_options for the Ch18 HTM cost cascade, nasdaq100_microstructure for the
    full-versus-screened comparison), which is exactly the population that leaks into
    rank-1 by raw Sharpe when the pin is absent.

    Read from each ``setup.yaml`` rather than from a list typed here, so a tenth case
    study declaring the key fails this rather than joining silently.
    """
    import yaml

    from case_studies.utils.strategy_analysis import UNIVERSE_RESTRICTIONS

    case_studies_dir = Path(__file__).parents[1] / "case_studies"
    declared: dict[str, str] = {}
    for setup_path in sorted(case_studies_dir.glob("*/config/setup.yaml")):
        setup = yaml.safe_load(setup_path.read_text()) or {}
        universe = ((setup.get("backtest") or {}).get("sweep") or {}).get("universe_filter")
        # "full" 和 "none" 都表示不受限制的投资范围，因此都不构成限制。
        if universe and str(universe).lower() not in ("full", "none"):
            declared[setup_path.parents[1].name] = str(universe)

    assert declared, "no case study declares backtest.sweep.universe_filter; the fixture moved"

    missing = sorted(name for name in declared if name not in UNIVERSE_RESTRICTIONS)
    assert not missing, (
        f"{missing} declare backtest.sweep.universe_filter and have no UNIVERSE_RESTRICTIONS "
        "entry, so rank-1 selection ranks their full-universe rows beside the screened ones "
        "by raw Sharpe and the declaration applies to nothing."
    )

    disagreeing = {
        name: (value, UNIVERSE_RESTRICTIONS[name])
        for name, value in declared.items()
        if UNIVERSE_RESTRICTIONS[name] != value
    }
    assert not disagreeing, (
        f"the declared canonical universe and the rank-1 pin disagree: {disagreeing}. "
        "The pin decides what the case study reports and the declaration decides what its "
        "sweep and cost pool read, so two values means two different strategies."
    )
