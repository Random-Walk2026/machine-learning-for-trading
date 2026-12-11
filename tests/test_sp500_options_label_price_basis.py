# 中文说明
# 标普 500 期权标签所用价格口径的回归测试。
"""Regression tests for the price bases used by the S&P 500 options labels."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns

NOTEBOOK = Path(__file__).parents[1] / "case_studies" / "sp500_options" / "02_labels.py"


def _assignment_nodes(*targets: str) -> list[ast.stmt]:
    # 中文说明
    # 按源码顺序返回给 ``targets`` 赋值的顶层语句。
    """The top-level assignments to ``targets``, in source order."""
    tree = ast.parse(NOTEBOOK.read_text())
    return [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and {target.id for target in node.targets if isinstance(target, ast.Name)}.intersection(
            targets
        )
    ]


def _bindings_by_name() -> tuple[dict[str, list[ast.stmt]], dict[int, int]]:
    # 中文说明
    # 返回所有绑定名称的顶层语句，分别按绑定的名称和源码顺序建立索引。
    #
    # 既包括赋值语句，也包括导入语句：笔记本会导入用于拆股防护的阈值，供状态判定逻辑比较。
    # 如果代码切片只解析赋值语句，这些阈值名称仍未绑定。
    """Every top-level statement that binds a name, indexed by that name and by source order.

    Imports as well as assignments: the notebook imports the split-guard thresholds its regime
    logic compares against, so a slice that resolved assignments only still left them unbound.
    """
    tree = ast.parse(NOTEBOOK.read_text())
    by_name: dict[str, list[ast.stmt]] = {}
    order: dict[int, int] = {}
    for position, node in enumerate(tree.body):
        if isinstance(node, ast.Assign):
            bound = [target.id for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.Import | ast.ImportFrom):
            bound = [alias.asname or alias.name.split(".")[0] for alias in node.names]
        else:
            continue
        order[id(node)] = position
        for name in bound:
            by_name.setdefault(name, []).append(node)
    return by_name, order


def _run_assignments(targets: tuple[str, ...], namespace: dict[str, object]) -> None:
    # 中文说明
    # 执行笔记本中生成 ``targets`` 的语句，以及为这些语句提供输入值的语句。
    #
    # 最初的写法只列出输出名称，每当笔记本在这些输出之间加入新的依赖项，代码就会出错。
    # 例如，为防范公司行动的影响，笔记本在 ``settlement`` 和 ``panel`` 之间加入了 ``regime``，
    # 并导入了两个阈值，导致切片中的 ``panel`` 引用了尚未绑定的名称。
    # 依赖关系由笔记本决定，因此切片会沿着这些依赖关系提取语句，
    # 以免在每个调用处重复列出依赖后又与笔记本脱节。
    #
    # 调用方已绑定的名称保持原样。测试正是借此用测试夹具中的数据框
    # 替换笔记本加载的数据，这也是仅提取切片而不执行整个笔记本的目的。
    # 如果这些名称也从笔记本中解析，就会覆盖正在测试的输入。
    """Execute the notebook statements that produce ``targets``, and the ones they read.

    Naming only the outputs was how this was written, and it broke every time the notebook grew
    something between them: a guard against corporate actions added ``regime`` and an import of
    two thresholds between ``settlement`` and ``panel``, and the sliced ``panel`` then referred
    to names nothing had bound. The dependency is the notebook's, so the slice follows it rather
    than being restated at each call site and going stale there.

    A name the caller already bound is left alone. That is how a test substitutes a fixture
    frame for what the notebook loads - the point of slicing rather than executing - so
    resolving those from the notebook too would overwrite the inputs under test.
    """
    by_name, order = _bindings_by_name()
    selected: dict[int, ast.stmt] = {}
    resolved: set[str] = set()
    pending = [(name, True) for name in targets]
    while pending:
        name, requested = pending.pop()
        if name in resolved or name not in by_name or (not requested and name in namespace):
            continue
        resolved.add(name)
        for node in by_name[name]:
            selected[order[id(node)]] = node
            value = getattr(node, "value", None)
            if value is None:
                continue
            pending.extend(
                (ref.id, False)
                for ref in ast.walk(value)
                if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load)
            )
    module = ast.Module(body=[selected[position] for position in sorted(selected)], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, NOTEBOOK, "exec"), namespace)


def test_vrp_rv_respects_splits_security_boundaries_and_segment_scale() -> None:
    dates = pl.date_range(pl.date(2020, 1, 1), pl.date(2020, 3, 10), eager=True)
    index = np.arange(len(dates))
    first_segment = index < 35
    adjusted = np.where(
        first_segment,
        np.linspace(100.0, 103.4, len(dates)),
        np.linspace(200.0, 203.4, len(dates)),
    )
    split = index >= 20
    raw_close = np.where(first_segment & split, adjusted / 2, adjusted)
    adj_factor = np.where(first_segment & split, 2.0, 1.0)
    bars = pl.DataFrame(
        {
            "timestamp": dates,
            "symbol": ["SPLT"] * len(dates),
            "sec_id": np.where(first_segment, 1, 2),
            "close": raw_close,
            "adj_factor": adj_factor,
        }
    )
    straddles = pl.DataFrame(
        {
            "timestamp": dates,
            "symbol": ["SPLT"] * len(dates),
            "iv_atm": [0.25] * len(dates),
        }
    )
    labels = pl.DataFrame(
        {
            "timestamp": dates,
            "symbol": ["SPLT"] * len(dates),
            "ret_to_expiry": np.linspace(-0.5, 0.5, len(dates)),
        }
    )

    def run_baseline(prices: pl.DataFrame) -> dict[str, object]:
        namespace = {
            "np": np,
            "pl": pl,
            "reconcile_underlying_log_returns": reconcile_underlying_log_returns,
            "load_sp500_daily_bars": lambda: prices,
            "load_sp500_options_straddles": lambda: straddles,
            "PRIMARY_LABEL": "ret_to_expiry",
            "RV_WINDOW": 21,
            "SESSIONS_PER_YEAR": 252,
            "dev": {"ret_to_expiry": labels},
        }
        _run_assignments(
            ("straddles", "underlying", "dense", "RV_COL", "annualised_rv", "realised", "baseline"),
            namespace,
        )
        return namespace

    baseline = run_baseline(bars)
    scaled = run_baseline(
        bars.with_columns(
            pl.when(pl.col("sec_id") == 2)
            .then(pl.col("close") * 11)
            .otherwise(pl.col("close"))
            .alias("close")
        )
    )
    baseline_rv = baseline["realised"]
    boundaries = baseline_rv.filter(pl.col("identity_boundary"))
    baseline_vrp = baseline["baseline"].sort("timestamp")
    scaled_vrp = scaled["baseline"].sort("timestamp")

    assert boundaries.height == 1
    assert boundaries["clean_log_return"].null_count() == 1
    assert baseline_vrp.select(["timestamp", "symbol"]).equals(
        scaled_vrp.select(["timestamp", "symbol"])
    )
    np.testing.assert_allclose(baseline_vrp["rv_21d"], scaled_vrp["rv_21d"], atol=1e-12)
    assert baseline_vrp["rv_21d"].max() < 0.01


def test_expiry_intrinsic_value_keeps_historical_close_basis() -> None:
    # 中文说明
    # 结算使用未复权收盘价，与挂牌行权价的价格口径一致。
    #
    # 这里的 `adj_factor` 为 4，因此，如果用拆股调整后的收盘价构造标签，
    # 就会按行权价计价基准的四分之一计算内在价值，把实际亏损报成盈利。
    # 测试直接运行笔记本自身的 `panel` 赋值语句，而非另行抄写这些语句，
    # 从而确保检查的是随笔记本发布的公式。
    """Settlement reads the unadjusted close, on the same basis as the listed strike.

    `adj_factor` is 4 here, so a label built from the split-adjusted close would price the
    intrinsic value at a quarter of the strike's basis and report a profit where there is
    a loss. Running the notebook's own `panel` assignments rather than a transcription of
    them is what makes the check bind to the shipped formula.
    """
    expiration = date(2020, 8, 31)
    signal = date(2020, 8, 3)
    bars = pl.DataFrame(
        {
            "timestamp": [expiration],
            "symbol": ["SPLT"],
            "close": [52.0],
            "adj_factor": [4.0],
            # 累计调整因子为 4，是因为历史上发生过拆股，这正是本测试关注的情况。
            # 状态检查读取的是单个交易日的调整因子，这里的值为 1，
            # 因为该合约的窗口内没有发生公司行动。如果标签的时间跨度涵盖此类事件，
            # 该标签就会被置为空值，不再计算价格。
            "adjustment_factor": [1.0],
        }
    )
    contract_returns = pl.DataFrame(
        {
            "feature_date": [signal],
            "expiration": [expiration],
            "symbol": ["SPLT"],
            "strike": [50.0],
            "entry_straddle_mid": [10.0],
        }
    )
    calendar = pl.DataFrame({"timestamp": [signal, expiration], "_bar": [0, 21]})
    namespace = {
        "pl": pl,
        "contract_returns": contract_returns,
        "calendar": calendar,
        "underlying": bars,
        "hedge_path": None,
        "accrued_hedge_pnl": lambda _: pl.DataFrame(
            {"timestamp": [signal], "symbol": ["SPLT"], "hedge_pnl_5d": [0.0]}
        ),
        "PRIMARY_LABEL": "ret_to_expiry",
    }

    _run_assignments(("panel", "settlement", "expiry_bar"), namespace)
    result = namespace["panel"]

    assert result["ret_to_expiry"].item() == 0.8
    assert result["dte_calendar"].item() == 28
    # 在信号发出后的下一个交易日入场，因此从信号日到期的 21 个交易日中，实际承担风险的是 20 个交易日。
    assert result["window"].item() == 20


def test_rv_window_is_counted_on_the_market_calendar_not_on_quoted_rows() -> None:
    # 中文说明
    # 如果市场开市但该股票缺少当日记录，对应窗口的计算结果必须为空值。
    #
    # 按股票自身的数据行计算窗口会把缺口跳过去。这样，21 个交易日的波动率虽然取了 21 行数据，
    # 实际跨度却超过 21 个交易日，而且不会有任何提示。两个股票代码使这项检查有了对照：
    # `FULL` 每个交易日都有交易，即使在 `GAPS` 缺失的交易日也保有波动率值，
    # 因此，简单地把更多结果置空的修复方法无法通过测试。
    """A session the market was open for and the stock missed must null the window.

    Counting the window on the stock's own rows closes over the absence, so a 21-session
    volatility spans 21 rows that cover more than 21 sessions and nothing says so. The
    two symbols are what makes the check bind: `FULL` trades every session and keeps its
    value on the session `GAPS` misses, so a fix that simply nulled more would fail here.
    """
    dates = pl.date_range(pl.date(2020, 1, 1), pl.date(2020, 3, 20), eager=True)
    n, hole = len(dates), 30
    frames = []
    for symbol in ("FULL", "GAPS"):
        frame = pl.DataFrame(
            {
                "timestamp": dates,
                "symbol": [symbol] * n,
                "sec_id": [1] * n,
                "close": np.linspace(100.0, 110.0, n),
                "adj_factor": [1.0] * n,
            }
        )
        frames.append(
            frame.filter(pl.col("timestamp") != dates[hole]) if symbol == "GAPS" else frame
        )
    bars = pl.concat(frames)

    namespace = {
        "np": np,
        "pl": pl,
        "reconcile_underlying_log_returns": reconcile_underlying_log_returns,
        "load_sp500_daily_bars": lambda: bars,
        "RV_WINDOW": 21,
        "SESSIONS_PER_YEAR": 252,
    }
    _run_assignments(("underlying", "dense", "RV_COL", "annualised_rv", "realised"), namespace)

    assert namespace["dense"].height == 2 * n, "the absent session is not reindexed back in"
    realised = namespace["realised"].sort(["symbol", "timestamp"])
    rv = {
        symbol: group["rv_21d"].to_list()
        for (symbol,), group in realised.group_by(["symbol"], maintain_order=True)
    }

    # 缺失的交易日当天和下一个交易日都没有收益率，
    # 而每个窗口需要 21 个收益率观测值。因此，从缺失日开始，直到其下一交易日的收益率也移出 21 个交易日的窗口为止，
    # 各窗口的观测值都不足，结果均为空值。
    assert rv["FULL"][21] is not None and rv["FULL"][hole] is not None
    assert rv["GAPS"][hole - 1] is not None
    assert all(value is None for value in rv["GAPS"][hole : hole + 22])
    assert rv["GAPS"][hole + 22] is not None


def test_notebook_rv_rolls_within_full_security_identity() -> None:
    assignments = _assignment_nodes("annualised_rv", "realised")

    assert len(assignments) == 2
    expression = "".join(ast.dump(node) for node in assignments)
    assert "reconcile_underlying_log_returns" in expression
    assert "clean_log_return" in expression
    assert "symbol" in expression
    assert "sec_id" in expression


def test_baseline_ic_uses_sorted_horizon_aware_hac() -> None:
    tree = ast.parse(NOTEBOOK.read_text())
    hac_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compute_ic_hac_stats"
    ]

    assert len(hac_calls) == 1
    keywords = {keyword.arg: keyword.value for keyword in hac_calls[0].keywords}
    # 带宽通过一个变量指定，其值取自实际观测到的窗口，而非写死的字面量。该标签
    # 到期时才能确定，因此每笔交易承担风险的期限各不相同。
    # 如果在这里使用常量，合约日历一有变动，它就会与数据不符。
    horizon = keywords["label_horizon"]
    assert isinstance(horizon, ast.Name)
    assert horizon.id == "LONGEST_WINDOW"
    window_bindings = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "LONGEST_WINDOW" for t in node.targets)
    ]
    assert len(window_bindings) == 1
    assert "max" in ast.dump(window_bindings[0])

    sorted_ic_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "ic" for target in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "sort"
    ]
    assert len(sorted_ic_assignments) == 1
    sort_call = sorted_ic_assignments[0].value
    assert isinstance(sort_call.args[0], ast.Constant)
    assert sort_call.args[0].value == "timestamp"
