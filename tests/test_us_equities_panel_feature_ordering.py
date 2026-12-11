# 中文说明
# 必须在计算完个股特征之后、计算横截面特征之前筛选合格股票。
#
# `us_equities_panel/03_financial_features` 计算两类特征。个股特征通过 `.over("symbol")` 按股票执行移位和滚动窗口运算，计数单位是*行*。如果在筛选后的数据框上运行，计数的就是符合条件的行，而非交易日。因此，对时而符合条件、时而不符合条件的股票，窗口会跨过它离开股票池的整段时间。在生产数据上实测，用错误方法计算 `ret_12m_skip`，有 14.38% 的行与正确方法的结果不一致，绝对差异的中位数为 0.1411；其所谓的“252 个交易日”回溯窗口中，36% 跨越了一年以上的日历时间（最长达 23.2 年）。
#
# 横截面特征在每个 `timestamp` 上排名，参与排名的只能是符合条件的股票。
#
# 因此，顺序是先在完整序列上计算个股特征，再筛选股票，最后计算横截面特征。下面两个测试都需要测试夹具中存在*资格中断的时段*，即某只股票中途离开股票池，之后又重新进入。如果没有这样的股票，两种顺序就无法区分，这也解释了为什么绘出的每张图看起来都没有问题。
"""The eligibility screen must sit between the per-symbol and cross-sectional features.

`us_equities_panel/03_financial_features` computes two kinds of feature. Per-symbol
features are shifts and rolling windows `.over("symbol")`, and those count *rows*: run
them on the screened frame and they count eligible rows instead of trading sessions, so
an intermittently eligible stock carries windows spanning the whole excursion. Measured
on production data, `ret_12m_skip` computed the wrong way disagrees with the right way on
14.38% of rows, with a median absolute difference of 0.1411, and 36% of its "252-session"
lookbacks span more than a calendar year (worst case 23.2 years).

Cross-sectional features rank over `timestamp` and must see only the eligible universe.

So the ordering is: per-symbol features on the complete series, then the screen, then the
cross-sectional features. Both tests below need a fixture with an *interior eligibility
gap* - a stock that leaves the universe and comes back. Without one the two orderings are
indistinguishable, which is why this defect read as fine in every rendered figure.
"""

from __future__ import annotations

import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

NOTEBOOK = Path("case_studies/us_equities_panel/03_financial_features.py")

# 筛选前，在完整序列上执行。
PER_SYMBOL_STEPS = (
    "compute_momentum_returns",
    "compute_volatility_sharpe",
    "compute_oscillators",
    "compute_trend_distance",
    "compute_rolling_liquidity",
)
# 筛选后，在筛选所得的数据框上执行。
CROSS_SECTIONAL_STEPS = (
    "compute_xs_ranks",
    "compute_xs_liquidity_reversion",
    "compute_composites",
)


def _notebook_tree() -> ast.Module:
    return ast.parse(NOTEBOOK.read_text())


def _is_literal_assignment(node: ast.stmt) -> bool:
    # 中文说明
    # 无需运行笔记本即可求值的顶层绑定。
    #
    # 流水线步骤引用的外部值都是普通字面量，例如期限列表和缩尾处理的上下界。这里的构造方式排除了访问文件系统或 `setup.yaml` 的绑定，因此下方的 exec 不会访问二者。
    """A top-level binding whose value can be evaluated without running the notebook.

    Everything a pipeline step closes over is a plain literal - horizon lists, winsor
    bounds. Bindings that call out to the filesystem or to `setup.yaml` are excluded
    by construction, so the exec below never touches either.
    """
    if not isinstance(node, ast.Assign):
        return False
    try:
        ast.literal_eval(node.value)
    except (ValueError, TypeError, SyntaxError):
        return False

    def bindable(target: ast.expr) -> bool:
        if isinstance(target, ast.Name):
            return True
        # `WINSOR_LOWER, WINSOR_UPPER = 0.01, 0.99` 通过元组解包绑定名称。
        return isinstance(target, ast.Tuple) and all(
            isinstance(element, ast.Name) for element in target.elts
        )

    return all(bindable(target) for target in node.targets)


def _load_notebook_functions(*wanted_names: str) -> dict[str, object]:
    # 中文说明
    # 执行笔记本中指定函数的定义，同时载入它们调用的函数和引用的外部值。
    #
    # 载入的是所有顶层函数，不限于指定的函数。流水线步骤会调用自己的辅助函数，如果在这里逐个列出它们的名称，那么下次只要提取一个新的辅助函数，测试就会失败，而无需等到执行顺序真正出错。
    """Exec the named notebook functions, plus what they call and close over.

    Every top-level function comes along, not only the ones asked for: a pipeline step
    calls its own helpers, and naming them here means the test breaks the next time one
    is extracted rather than the next time the ordering does.
    """
    tree = _notebook_tree()
    wanted = set(wanted_names)
    support = [node for node in tree.body if _is_literal_assignment(node)]
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    missing = wanted - {node.name for node in definitions}
    assert not missing, f"{NOTEBOOK} no longer defines {sorted(missing)}"
    module = ast.Module(body=support + definitions, type_ignores=[])
    namespace: dict[str, object] = {"np": np, "pl": pl}
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    return {name: namespace[name] for name in wanted_names}


# `contiguous_run("session", "symbol")` 来自 `case_studies.utils.feature_engineering`。
# 这里直接写出其实现，因为该模块还包含本阶段的绘图辅助函数，导入它会连带导入 `utils.config`，而后者要求磁盘上存在数据目录。出于同样的原因，执行下方笔记本函数时，作用域中只有 numpy 和 polars，测试夹具也遵循这一限制。
CONTIGUOUS_RUN = (
    (pl.col("session").diff().over("symbol", order_by="session") != 1)
    .fill_null(False)
    .cum_sum()
    .over("symbol", order_by="session")
    .cast(pl.UInt32)
)


@pytest.fixture
def gapped_panel() -> pl.DataFrame:
    # 中文说明
    # 两只股票，覆盖 400 个交易日，其中一只中途离开合格股票池，之后又重新进入。
    #
    # `GAPPY` 在交易日 120-219 的成交价低于 $5 的门槛，此前和此后均高于门槛，因此其符合条件的历史记录中间有一段长达 100 个交易日的缺口。`CLEAN` 始终留在股票池中。价格按确定的线性路径上升，因此可以手算出精确的预期值。
    #
    # 缺口内 `returns` 和 `dollar_volume` 的取值与缺口两侧截然不同。因此，Amihud 窗口可以区分两种顺序：在完整序列上计算滚动均值时，必然会计入缺口内的值；在筛选后的数据框上计算时，则会跳过这些值，取到早一百个交易日的行。`adv_21d` 固定为远高于 $1M 门槛的常数，因此股票是否符合条件完全由价格决定，缺口的范围也与测试中的断言完全一致。
    #
    # `session` 是市场交易日计数器，笔记本以它为键，关联跳过最近一个月的回溯数据。两只股票在这 400 个交易日中每天都有成交，因此这里的交易日编号与行位置一致，仅凭按行移位的特征就能区分筛选后的数据框和完整数据框。
    """Two stocks over 400 sessions; one leaves the eligible universe and returns.

    `GAPPY` trades under the $5 floor for sessions 120-219 and clears it either side,
    so its eligible history has a 100-session interior gap. `CLEAN` never leaves. The
    price path is a deterministic ramp so a hand-computed expectation is exact.

    Inside the gap `returns` and `dollar_volume` take values sharply unlike the ones
    either side of it. That is what makes the Amihud window discriminating: a rolling
    mean taken over the complete series has to pick the gap values up, and one taken
    over the screened frame reaches past them to rows a hundred sessions earlier.
    `adv_21d` is pinned to a constant well above the $1M floor so that eligibility is
    driven purely by price and the gap has exactly the extent the tests assert.

    `session` is the market's session counter, which the notebook joins the skip-month
    lookbacks on. Both stocks print on every one of the 400 sessions, so here the
    counter and the row position coincide - which is what lets a screened frame be
    told apart from a complete one by row-shifted features alone.
    """
    start = date(2000, 1, 3)
    rows = []
    for i in range(400):
        stamp = start + timedelta(days=i)
        gapped = 120 <= i < 220
        # CLEAN：100.0, 100.1, 100.2, ... 始终远高于价格门槛。
        rows.append(
            {
                "symbol": "CLEAN",
                "timestamp": stamp,
                "session": i,
                "close": 100.0 + i * 0.1,
                "adj_close": 100.0 + i * 0.1,
                "adj_high": 100.0 + i * 0.1,
                "adj_low": 100.0 + i * 0.1,
                "volume": 1_000_000.0,
                "returns": 0.01,
                "dollar_volume": 1_000_000_000.0,
                "adv_21d": 1_000_000_000.0,
            }
        )
        # GAPPY：通常为 50 + i/10，缺口期间则为 1.0（属于低价股），这段时间的波动也大得多，成交清淡得多。
        rows.append(
            {
                "symbol": "GAPPY",
                "timestamp": stamp,
                "session": i,
                "close": 1.0 if gapped else 50.0 + i * 0.1,
                "adj_close": 1.0 if gapped else 50.0 + i * 0.1,
                "adj_high": 1.0 if gapped else 50.0 + i * 0.1,
                "adj_low": 1.0 if gapped else 50.0 + i * 0.1,
                "volume": 1_000_000.0,
                "returns": 0.50 if gapped else 0.01,
                "dollar_volume": 2_000_000.0 if gapped else 1_000_000_000.0,
                "adv_21d": 1_000_000_000.0,
            }
        )
    # 按本阶段的方式分配 `_run`：在筛选前对完整序列划分连续区段，这样窗口就不会跨过该股没有成交的交易日。两只股票在这 400 个交易日中每天都有成交，因此各自只有一个连续区段，不影响本模块对两种顺序的比较。这里筛掉记录的原因是股票不符合条件，而非缺少行情。这与 03_financial_features 一致，它先在 `raw_df` 上给连续区段编号，再进行筛选。
    return (
        pl.DataFrame(rows).sort(["symbol", "timestamp"]).with_columns(CONTIGUOUS_RUN.alias("_run"))
    )


ELIGIBLE = (pl.col("close") > 5.0) & (pl.col("adv_21d") > 1_000_000)


def test_fixture_really_has_an_interior_eligibility_gap(gapped_panel: pl.DataFrame) -> None:
    # 中文说明
    # 检验测试本身的前提：如果夹具没有缺口，两种顺序就会得出相同的结果。
    """Guard the guard: a fixture without a gap would make both orderings agree."""
    eligible = gapped_panel.filter(ELIGIBLE)
    per_symbol = eligible.group_by("symbol").agg(pl.len().alias("n"))
    counts = dict(zip(per_symbol["symbol"], per_symbol["n"]))
    assert counts["CLEAN"] == 400
    assert counts["GAPPY"] == 300, "GAPPY must lose exactly the 100-session gap"

    gappy = eligible.filter(pl.col("symbol") == "GAPPY").sort("timestamp")
    spans = gappy["timestamp"].diff().drop_nulls().dt.total_days()
    assert spans.max() == 101, "the gap must be interior, not a truncated head or tail"


def test_per_symbol_features_count_sessions_not_eligible_rows(
    gapped_panel: pl.DataFrame,
) -> None:
    # 中文说明
    # 多期限收益率必须向前回溯 252 个交易日，而非筛选后保留的 252 行。
    #
    # 这一步包含两种计算方式，出错时的表现不同。`ret_12m_skip` 以交易日编号为键进行关联，因此在筛选后的数据框上，它不会给出错误的数值，而是根本得不到数值：所需的行不存在，返回的特征为空值。`ret_252d` 按行移位，因此筛选后的数据框会在没有任何提示的情况下给它一个比所需日期早一百个交易日的价格，导致结果错误。这里对两种情况都设置了断言，因为只有第二种会悄然出错。
    """The multi-horizon returns must reach back 252 sessions, not 252 surviving rows.

    Two constructions live in this step and they fail differently. `ret_12m_skip` joins
    on the session counter, so a screened frame does not give it a wrong answer, it
    gives it no answer: the row it needs is absent and the feature comes back null.
    `ret_252d` is a row shift, so a screened frame silently hands it a price from a
    hundred sessions further back and it comes back wrong. Both are asserted here,
    because only the second one fails quietly.
    """
    (compute_momentum_returns,) = _load_notebook_functions("compute_momentum_returns").values()

    correct = compute_momentum_returns(gapped_panel).filter(ELIGIBLE)
    wrong = compute_momentum_returns(gapped_panel.filter(ELIGIBLE))

    # GAPPY 的最后一个交易日索引为 399，因此正确的跳月动量窗口从交易日 399-252=147 延伸到交易日 399-21=378。交易日 147 位于*缺口内*，其价格仍可查到，因为当天股票有成交，只是不符合筛选条件。
    last = gapped_panel.filter(pl.col("symbol") == "GAPPY")["timestamp"].max()
    price = dict(
        zip(
            gapped_panel.filter(pl.col("symbol") == "GAPPY")["timestamp"],
            gapped_panel.filter(pl.col("symbol") == "GAPPY")["adj_close"],
        )
    )
    stamps = sorted(price)
    expected = price[stamps[378]] / price[stamps[147]] - 1

    got = correct.filter((pl.col("symbol") == "GAPPY") & (pl.col("timestamp") == last))[
        "ret_12m_skip"
    ].item()
    assert got == pytest.approx(expected, rel=1e-12), (
        "computed on the complete series, the 12-1 window must span sessions 147->378"
    )

    # 在筛选后的数据框中，关联所需的交易日已被滤除，因此该特征为空值，而非错误数值。这是两种失败方式中较安全的一种。
    got_wrong = wrong.filter((pl.col("symbol") == "GAPPY") & (pl.col("timestamp") == last))[
        "ret_12m_skip"
    ].item()
    assert got_wrong is None, (
        "on a screened frame the session-keyed lookback must find nothing, not something"
    )

    # `ret_252d` 按行移位计算，这种算法会悄然给出错误结果。
    # 正确算法用交易日 399 的价格与缺口内交易日 147 的价格比较。错误算法中，GAPPY 有 300 行符合条件的记录，因此交易日 399 对应合格行 299。向前移 252 行会落到合格行 47，即交易日 47，比所需日期早了两百个交易日。（译注：原文作“两百个交易日”，但按上述索引计算，147 − 47 = 100，实际早了 100 个交易日。）
    expected_252 = price[stamps[399]] / price[stamps[147]] - 1
    got_252 = correct.filter((pl.col("symbol") == "GAPPY") & (pl.col("timestamp") == last))[
        "ret_252d"
    ].item()
    assert got_252 == pytest.approx(expected_252, rel=1e-12), (
        "computed on the complete series, the 252-session window must span 147->399"
    )

    expected_252_wrong = price[stamps[399]] / price[stamps[47]] - 1
    got_252_wrong = wrong.filter((pl.col("symbol") == "GAPPY") & (pl.col("timestamp") == last))[
        "ret_252d"
    ].item()
    assert got_252_wrong == pytest.approx(expected_252_wrong, rel=1e-12)
    assert got_252 != pytest.approx(got_252_wrong, rel=1e-6), (
        "fixture does not discriminate the two orderings"
    )

    # CLEAN 没有缺口，因此两种顺序在这只股票上的结果必须一致。
    for frame in (correct, wrong):
        clean = frame.filter(pl.col("symbol") == "CLEAN").sort("timestamp")["ret_12m_skip"]
        assert clean.drop_nulls().len() == 400 - 252


def test_rolling_liquidity_counts_sessions_not_eligible_rows(
    gapped_panel: pl.DataFrame,
) -> None:
    # 中文说明
    # `amihud_illiq` 是 21 个交易日的滚动均值，计算时不得跳过缺口、将两侧的数据拼在一起。
    """`amihud_illiq` is a 21-session rolling mean and must not close over the gap."""
    (compute_rolling_liquidity,) = _load_notebook_functions("compute_rolling_liquidity").values()

    correct = compute_rolling_liquidity(gapped_panel).filter(ELIGIBLE)
    wrong = compute_rolling_liquidity(gapped_panel.filter(ELIGIBLE))

    gappy = gapped_panel.filter(pl.col("symbol") == "GAPPY").sort("timestamp")
    stamps = list(gappy["timestamp"])
    ratio = [
        abs(r) / (dv + 1) for r, dv in zip(gappy["returns"], gappy["dollar_volume"], strict=True)
    ]
    # 交易日 220 是 GAPPY 在缺口后重新符合条件的首个交易日。其 21 个交易日的窗口覆盖交易日 200..220，包括缺口内的二十个交易日和当天。
    first_after_gap = stamps[220]
    expected = sum(ratio[200:221]) / 21

    got = correct.filter((pl.col("symbol") == "GAPPY") & (pl.col("timestamp") == first_after_gap))[
        "amihud_illiq"
    ].item()
    assert got == pytest.approx(expected, rel=1e-12), (
        "on the complete series the Amihud window must cover the 21 sessions before it, "
        "which lie inside the gap"
    )

    # 在筛选后的数据框上，同一行的窗口会向前跨过缺口，取到缺口前的二十个合格交易日，即早了一百个交易日的 100..119。因此结果必然不同，而且按夹具中的取值，差距会很大。
    eligible_ratio = [ratio[i] for i in range(400) if not (120 <= i < 220)]
    expected_wrong = (sum(eligible_ratio[100:120]) + ratio[220]) / 21
    got_wrong = wrong.filter(
        (pl.col("symbol") == "GAPPY") & (pl.col("timestamp") == first_after_gap)
    )["amihud_illiq"].item()
    assert got_wrong == pytest.approx(expected_wrong, rel=1e-12)

    assert got != pytest.approx(got_wrong, rel=1e-6), (
        "fixture does not discriminate the two orderings for the Amihud window"
    )
    assert got > got_wrong * 100, (
        "the gap sessions are thin and volatile, so the correct window must be far larger"
    )


def test_notebook_applies_the_screen_between_the_two_kinds_of_feature() -> None:
    # 中文说明
    # 执行顺序由流水线代码单元决定，因此直接对源码中的顺序做断言。
    #
    # 这项测试用于防止回归。上面的行为测试表明两种顺序会产生不同结果，这项测试则明确规定笔记本实际采用哪种顺序。
    """The ordering lives in the pipeline cell, so assert it in the source.

    This is the regression guard. The behavioural tests above show the two orderings
    differ; this one pins which order the notebook actually uses.
    """
    tree = _notebook_tree()
    piped: dict[str, tuple[int, str]] = {}  # 步骤 -> (lineno, 赋值目标)
    screen_lineno: int | None = None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not node.targets:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        for call in (n for n in ast.walk(node.value) if isinstance(n, ast.Call)):
            func = call.func
            if isinstance(func, ast.Attribute) and func.attr == "pipe" and call.args:
                arg = call.args[0]
                if isinstance(arg, ast.Name):
                    piped[arg.id] = (arg.lineno, target.id)
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "filter"
                and isinstance(func.value, ast.Name)
                and func.value.id == "raw_df"
                and target.id == "df"
            ):
                screen_lineno = node.lineno

    assert screen_lineno is not None, (
        "expected a `df = raw_df.filter(...)` applying the eligibility screen"
    )

    for step in PER_SYMBOL_STEPS:
        assert step in piped, f"{step} is no longer piped in {NOTEBOOK}"
        lineno, target = piped[step]
        assert lineno < screen_lineno, (
            f"{step} is a per-symbol shift/rolling step and must run BEFORE the screen "
            f"(line {lineno} vs screen at {screen_lineno}); on the screened frame its "
            "windows count eligible rows instead of trading sessions"
        )
        assert target == "raw_df", f"{step} must build on the complete series, not {target!r}"

    for step in CROSS_SECTIONAL_STEPS:
        assert step in piped, f"{step} is no longer piped in {NOTEBOOK}"
        lineno, target = piped[step]
        assert lineno > screen_lineno, (
            f"{step} ranks over `timestamp` and must run AFTER the screen "
            f"(line {lineno} vs screen at {screen_lineno}); ranking against ineligible "
            "names is not the ranking the strategy sorts on"
        )
        assert target == "df", f"{step} must build on the screened frame, not {target!r}"


def test_every_piped_step_is_classified() -> None:
    # 中文说明
    # 新增步骤必须归类，以免悄然脱离测试覆盖。
    #
    # `PER_SYMBOL_STEPS` 和 `CROSS_SECTIONAL_STEPS` 构成一份允许列表，上面的顺序测试会遍历这两组步骤。如果没有这条断言，即使换个函数名把 #235 的缺陷原样引回，整套测试仍会通过。
    """A new step must be classified, not silently unguarded.

    `PER_SYMBOL_STEPS` and `CROSS_SECTIONAL_STEPS` are an allowlist, and the ordering
    test above iterates them. Without this assertion #235 could be reintroduced
    verbatim under a new function name and the suite would stay green.
    """
    tree = _notebook_tree()
    piped = {
        arg.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for call in ast.walk(node.value)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "pipe"
        and call.args
        for arg in [call.args[0]]
        if isinstance(arg, ast.Name)
    }
    classified = set(PER_SYMBOL_STEPS) | set(CROSS_SECTIONAL_STEPS)
    unclassified = piped - classified
    assert not unclassified, (
        f"{sorted(unclassified)} are piped in {NOTEBOOK} but classified neither "
        "per-symbol nor cross-sectional. Add each to the right tuple: a windowed step "
        "on the screened frame is the #235 defect, and this list is what guards it."
    )
    assert not classified - piped, f"{sorted(classified - piped)} are listed but no longer piped"


def _pipeline_assignments() -> dict[str, list[ast.Assign]]:
    # 中文说明
    # 按目标名称归类的模块级 `raw_df = ...` / `df = ...` 赋值语句。
    """Module-level `raw_df = ...` / `df = ...` assignments, by target name."""
    out: dict[str, list[ast.Assign]] = {"raw_df": [], "df": []}
    for node in ast.parse(NOTEBOOK.read_text()).body:
        if isinstance(node, ast.Assign) and node.targets:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in out:
                out[target.id].append(node)
    return out


def test_no_cross_sectional_work_before_the_screen_and_no_windows_after() -> None:
    # 中文说明
    # 检测直接写在赋值语句中、未通过 `.pipe` 调用的运算是否违反顺序要求。
    #
    # 按步骤检查的测试只能识别 `.pipe(fn)`。如果直接在 `raw_df` 的赋值语句中加入排名运算，或在 `df` 的赋值语句中加入滚动窗口，该测试就会漏检。
    """Catch an ordering violation written inline instead of through `.pipe`.

    The step-based test only sees `.pipe(fn)`. A rank added directly to a `raw_df`
    assignment, or a rolling window added to a `df` one, would slip past it.
    """
    assigns = _pipeline_assignments()

    def over_keys(node: ast.AST) -> set[str]:
        found = set()
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "over"
            ):
                for arg in call.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        found.add(arg.value)
        return found

    for node in assigns["raw_df"]:
        assert "timestamp" not in over_keys(node), (
            f'{NOTEBOOK}:{node.lineno}: a cross-sectional `.over("timestamp")` is computed '
            "on raw_df, before the eligibility screen. It would rank each stock against "
            "names the strategy could not have traded."
        )

    windowed = {"shift", "rolling_mean", "rolling_std", "rolling_sum", "rolling_max", "rolling_min"}
    for node in assigns["df"]:
        for call in ast.walk(node):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                assert call.func.attr not in windowed, (
                    f"{NOTEBOOK}:{node.lineno}: `{call.func.attr}` is a per-symbol window "
                    "computed on the screened frame, so it counts eligible rows rather than "
                    "trading sessions. That is #235."
                )


SCREENED_NOTEBOOKS = (
    "01_feasibility_analysis.py",
    "02_labels.py",
    "03_financial_features.py",
    "04_model_based_features.py",
)


def test_every_stage_screens_on_the_printed_price() -> None:
    # 中文说明
    # 在全部四个阶段防止 #146 再现。
    #
    # `adj_close` 和 `adj_volume` 的计算都要除以从当前行到供应商文件中*最后一个*交易日的累计拆股和分红因子。因此，对 `adj_close` 设置 $5 的价格门槛，会让筛选结果受到决策日尚未发生的公司行动影响。`close` 和 `close * volume` 对应的才是当天成交记录中的收盘价和成交额。
    """Guard #146 across all four stages.

    `adj_close` and `adj_volume` are divided by the cumulative split-and-dividend
    factor from the row to the *last* session in the vendor file, so a $5 floor on
    `adj_close` screens on corporate actions that had not happened at the decision
    date. `close` and `close * volume` are what the tape carried on the day.
    """
    case_dir = NOTEBOOK.parent
    for stem in SCREENED_NOTEBOOKS:
        src = (case_dir / stem).read_text()
        assert 'pl.col("adj_close") > MIN_PRICE' not in src, (
            f"{stem}: the price floor reads `adj_close`, which is anchored at the end of "
            "the vendor file. That is #146."
        )
        assert 'pl.col("adj_close") * pl.col("adj_volume")' not in src, (
            f"{stem}: dollar volume is built from the adjusted columns, which retains the "
            "end-anchored dividend factor. Use `close * volume`. That is #146."
        )
