# 中文说明
# 跨案例的成本图必须说明，每个未出现在图中的案例研究究竟被哪项检查排除。
#
# `load_carrier_cost_curves` 过去对四种不同的检查结果都只用一条
# `continue` 跳过，因此，当某个案例研究没有出现在 `20_strategy_synthesis/06_cost_survival`
# 中时，原因无从查起。曾有三个案例研究同时缺失，原因各不相同，
# 要弄清各自的原因，必须为每个案例研究手写一条注册库查询。
# 这些测试要求加载器报告它已经查明的原因，并按选择规则解析每个策略载体，
# 而不是直接使用粘贴进来的哈希值。
"""A cross-study cost chart has to say which check dropped each absent case study.

`load_carrier_cost_curves` used to answer four different questions with a bare
`continue`, so a case study missing from `20_strategy_synthesis/06_cost_survival`
left no trace of why. Three were missing at once for three different reasons and
establishing which was which took a hand-written registry query per case study.
These tests hold the loader to reporting the reason it already knows, and to
resolving every carrier through the selection rule rather than a pasted hash.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import analytics
from case_studies.utils.analytics import load_carrier_cost_curves

CARRIER_BACKTEST = "carrier_val_backtest"
CARRIER_TRAINING = "carrier_training"


def _spec(method: str, *, commission_bps: float = 0.0) -> str:
    # 中文说明
    # 一份规范的回测规格，指定在某一成本水平下使用的一种交易方案。
    """A canonical backtest spec naming one trading scheme at one cost level."""
    return json.dumps(
        {
            "version": 2,
            "strategy": {"signal": {"method": method, "top_k": 10}, "allocation": None},
            "backtest_config": {
                "commission": {"rate": commission_bps / 10_000.0},
                "slippage": {"rate": 0.0},
            },
        }
    )


def _registry(
    path: Path,
    *,
    carrier_method: str = "slot_persistent_signal_exit",
    sweep_method: str | None = None,
    cost_levels: tuple[float, ...] = (0.0, 5.0, 10.0),
    carrier_backtest_row: bool = True,
) -> None:
    # 中文说明
    # 一个注册库，其中包含一次策略载体回测，也可以包含一组成​​本扫描回测。
    #
    # `sweep_method` 为 None 时，不登记任何成本扫描回测；指定方法名时，
    # 则在每个成本水平下登记一次采用该交易方案的成本敏感性回测。注册库只包含
    # 加载器会读取的列，因为如果测试夹具照搬生产库的模式，
    # 就等于又实现了一遍同一套模式。
    """A registry holding one carrier backtest and an optional cost sweep beside it.

    `sweep_method` None registers no cost sweep at all; a method name registers one
    cost-sensitivity backtest per level running that scheme. Only the columns the
    loader reads are present, because a fixture that mirrors the production schema
    is a second implementation of it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, label TEXT);
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT,
                spec_json TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, total_return REAL,
                max_drawdown REAL
            );
            """
        )
        db.execute("INSERT INTO training_runs VALUES (?, 'fwd_ret_1d')", (CARRIER_TRAINING,))
        db.execute(
            "INSERT INTO prediction_sets VALUES ('carrier_pred', ?, 'validation')",
            (CARRIER_TRAINING,),
        )
        if carrier_backtest_row:
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, 'carrier_pred', 'signal', ?)",
                (CARRIER_BACKTEST, _spec(carrier_method)),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, 1.5, 0.2, -0.1)", (CARRIER_BACKTEST,)
            )
        if sweep_method is not None:
            for level in cost_levels:
                db.execute(
                    "INSERT INTO backtest_runs VALUES (?, 'carrier_pred', 'cost_sensitivity', ?)",
                    (f"cost_{level}", _spec(sweep_method, commission_bps=level)),
                )
                db.execute(
                    "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.2)",
                    (f"cost_{level}", 1.5 - level / 20.0),
                )


@pytest.fixture
def case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # 中文说明
    # 一个用作测试夹具的案例研究，有独立的注册库，能够解析出已知的策略载体。
    #
    # 这里直接替换解析器，不向它提供输入数据，因为要测试的是加载器如何处理
    # 传给它的策略载体，而不是如何通过排名选出载体。
    """One fixture case study with its own registry, resolving to a known carrier.

    The resolver is replaced rather than fed, because what is under test is what the
    loader does with the carrier it is handed - not the ranking that picks one.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    from case_studies.utils import strategy_analysis

    monkeypatch.setattr(
        strategy_analysis,
        "resolve_canonical_rank1_lineage",
        lambda cs, **kwargs: {
            "training_hash": CARRIER_TRAINING,
            "val_backtest_hash": CARRIER_BACKTEST,
            "family": "gbm",
            "config_name": "default",
            "label": "fwd_ret_1d",
        },
    )
    return "fixture_case_study"


def _only_exclusion(case_study: str) -> dict[str, str]:
    result = load_carrier_cost_curves([case_study])
    assert result.curves.is_empty()
    assert result.exclusions.height == 1
    return result.exclusions.row(0, named=True)


def test_an_absent_registry_is_reported_rather_than_skipped(case_study: str) -> None:
    row = _only_exclusion(case_study)
    assert row["reason"] == "no registry"
    # 报告实际查找的路径，让读者能分清注册库确实缺失，还是进程
    # 把路径解析到了别处。当 `ML4T_OUTPUT_DIR` 下没有该案例研究的注册库时，
    # `_cs_dir` 会回退到检出的代码目录，而读者恰恰需要看到
    # 这个回退路径。
    assert row["detail"].endswith(f"{case_study}/run_log/registry.db does not exist")


def test_a_carrier_that_does_not_resolve_carries_the_failure_into_the_reason(
    case_study: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _registry(tmp_path / case_study / "run_log" / "registry.db", sweep_method=None)
    from case_studies.utils import strategy_analysis

    def _raise(cs: str, **kwargs: object) -> dict[str, str]:
        raise RuntimeError("the field was ruined")

    monkeypatch.setattr(strategy_analysis, "resolve_canonical_rank1_lineage", _raise)

    row = _only_exclusion(case_study)
    assert row["reason"] == "carrier does not resolve"
    assert "RuntimeError" in row["detail"]
    assert "the field was ruined" in row["detail"]


def test_a_carrier_whose_validation_backtest_is_gone_says_which_hash_was_looked_up(
    case_study: str, tmp_path: Path
) -> None:
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        sweep_method=None,
        carrier_backtest_row=False,
    )
    row = _only_exclusion(case_study)
    assert row["reason"] == "carrier has no validation backtest row"
    assert CARRIER_BACKTEST in row["detail"]


def test_a_lineage_with_no_cost_sweep_names_the_carrier_it_looked_for(
    case_study: str, tmp_path: Path
) -> None:
    _registry(tmp_path / case_study / "run_log" / "registry.db", sweep_method=None)
    row = _only_exclusion(case_study)
    assert row["reason"] == "no cost sweep on the carrier's lineage"
    assert CARRIER_TRAINING in row["detail"]
    assert "gbm/default on fwd_ret_1d" in row["detail"]


def test_a_sweep_on_another_strategy_is_distinguished_from_no_sweep_at_all(
    case_study: str, tmp_path: Path
) -> None:
    # 中文说明
    # 整个文件要区分的就是下面两种情况。
    #
    # 一个策略载体的谱系用另一种交易方案做过成本扫描，另一个载体的谱系
    # 从未做过成本扫描。两者都不会出现在图中，但结论不同：
    # 前者针对错误的策略做了扫描，后者则根本没有运行扫描。
    # NASDAQ-100 和 ETF 案例各属其中一种情况，
    # 而当时这一章无法区分两者。
    """The distinction this whole file exists for.

    A carrier whose lineage was swept under a different trading scheme and one whose
    lineage was never swept are both absent from the chart and are not the same
    finding: the first is a sweep pointed at the wrong strategy, the second is a
    sweep that never ran. NASDAQ-100 and ETFs were each one of these and the chapter
    could not tell them apart.
    """
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="equal_weight_top_k",
    )
    row = _only_exclusion(case_study)
    assert row["reason"] == "cost sweep is on a different strategy"
    assert "3 cost_sensitivity backtests" in row["detail"]
    assert "slot_persistent_signal_exit" in row["detail"]


def test_a_carrier_with_its_own_sweep_draws_a_curve_and_is_not_excluded(
    case_study: str, tmp_path: Path
) -> None:
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="slot_persistent_signal_exit",
    )
    result = load_carrier_cost_curves([case_study])
    assert result.exclusions.is_empty()
    assert result.curves.height == 3
    assert sorted(result.curves["cost_bps"].to_list()) == [0.0, 5.0, 10.0]


def test_every_case_study_asked_for_is_either_drawn_or_explained(
    case_study: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 这项不变量让读者能看出案例缺失的原因，无须猜测。
    #
    # 如果一个案例研究在两个数据框中都找不到，说明某项检查排除了它，
    # 却没有报告任何信息。这个加载器以前就是如此。
    """The invariant that makes an absence readable rather than a guess.

    A case study that is in neither frame has been dropped by a check that reports
    nothing, which is the state this loader was in.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    drawn = "drawn_case_study"
    _registry(
        tmp_path / drawn / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="slot_persistent_signal_exit",
    )
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="equal_weight_top_k",
    )
    asked = [case_study, drawn, "case_study_with_no_registry"]
    result = load_carrier_cost_curves(asked)

    accounted = set(result.curves["case_study"].to_list()) | set(
        result.exclusions["case_study"].to_list()
    )
    assert accounted == set(asked)
    assert not (
        set(result.curves["case_study"].to_list()) & set(result.exclusions["case_study"].to_list())
    )


def test_the_loader_resolves_every_carrier_and_names_none_of_them() -> None:
    # 中文说明
    # 加载器不对个别案例研究做特殊处理，也不硬编码谱系标识。
    #
    # `_NASDAQ_ENSEMBLE_TRAINING_HASH = "a9f04b886b9a"` 原先定义在这个函数旁边，
    # 使一个案例研究绕过了解析器。2026-09-05 的注册库重置替换了它所指的谱系，
    # 此后这个字面量匹配不到任何记录，NASDAQ-100 就悄然从图中消失了。
    # 哈希值标识的是某个谱系，而非选择规则，因此下次重建还会使它失效。
    # 这项检查防的是这种写法，而不只是那一个值。
    """No case-study special case and no pasted lineage inside the loader.

    `_NASDAQ_ENSEMBLE_TRAINING_HASH = "a9f04b886b9a"` sat beside this function and
    routed one case study around the resolver. The 2026-09-05 registry reset replaced
    the lineage it named, the literal then matched zero rows, and NASDAQ-100 silently
    left the chart. A hash names a lineage rather than a rule, so the next rebuild
    kills it again; the guard is against the shape, not against that one value.
    """
    source = Path(analytics.__file__).read_text()
    tree = ast.parse(source)
    loader = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_carrier_cost_curves"
    )

    # 检查范围覆盖整个模块，因为那两个失效的字面量都是加载器按名称引用的
    # 模块级常量。如果只扫描函数体，测试就会通过，
    # 尽管硬编码的哈希值就在函数上方十行处。
    hex_literals = sorted(
        {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.fullmatch(r"[0-9a-f]{8,}", node.value)
        }
    )
    assert hex_literals == [], (
        f"case_studies/utils/analytics.py carries the literals {hex_literals}; a "
        "registry identity belongs to the resolver, which is re-read every run"
    )

    known_case_studies = set(analytics.CASE_STUDY_IDS)
    named = [
        node.value
        for node in ast.walk(loader)
        if isinstance(node, ast.Constant) and node.value in known_case_studies
    ]
    assert named == [], (
        f"load_carrier_cost_curves special-cases {named}; every case study resolves "
        "its carrier through the same rule"
    )


def test_a_load_that_draws_nothing_still_carries_the_reasons(case_study: str) -> None:
    # 中文说明
    # 所有案例都被排除的情形。全新克隆的仓库没有任何注册库时，就会出现这种情况。
    #
    # `06_cost_survival` 在一条曲线也加载不到时会抛出异常。以前，异常消息只说
    # 什么也没找到，而打印原因的语句写在抛出异常的下一行，永远不会执行。
    # 这些原因就是诊断结果，加载器已经逐一查明，因此异常消息中应当包含
    # 这些原因。笔记本抛出异常时使用的就是 `exclusion_lines`。
    """The all-excluded case, which is what a clean clone with no registries reaches.

    `06_cost_survival` refuses when no curve loads, and the refusal used to carry only that
    nothing was found - the reasons were printed on the line after it and never ran. They are
    the diagnosis, and the loader has already established each one, so they belong in the
    message. `exclusion_lines` is what the notebook raises with.
    """
    loaded = load_carrier_cost_curves([case_study])
    assert loaded.curves.is_empty()
    lines = loaded.exclusion_lines()
    assert len(lines) == 1
    assert lines[0].startswith("  no curve for ")
    assert "no registry" in lines[0]

    # 这是笔记本构造异常消息的格式。原先的缺陷是消息只报告失败，却丢掉了原因；
    # 这条断言检查消息中是否保留了这些原因。
    refusal = "\n".join(
        ["No Ch18 cost-sensitivity backtests found for any deployed carrier", *lines]
    )
    assert "no registry" in refusal
    assert refusal.count("\n") == 1


def test_exclusion_lines_is_empty_when_every_case_study_drew_a_curve(
    case_study: str, tmp_path: Path
) -> None:
    # 中文说明
    # 阴性对照：没有案例被排除，就没有原因要报告，也不应凭空生成一行说明。
    """Negative control: nothing excluded, nothing to say, and no line invented for it."""
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="slot_persistent_signal_exit",
    )
    loaded = load_carrier_cost_curves([case_study])
    assert loaded.curves.height == 3
    assert loaded.exclusion_lines() == []
