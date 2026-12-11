# 中文说明
# 当价格面板覆盖的标的少于预测数据时，运行器只报告这一情况，不据此调整回测。
#
# 向量化执行路径根据预测数据框计算 `gross_ret = weight *
# y_true`，读取 `prices` 只为确定调仓日历。
# 无论面板包含哪些标的，决策日期都是同一组。因此，
# 即使调小 `MAX_SYMBOLS`，预览执行的仍是生产规模的参数扫描，
# 每次回测的计算成本也与生产运行相同。在 us_firm_characteristics/11_backtest 上实测，
# 分别用 300 个和 3,708 个标的运行 32 次回测，各列结果均一致到小数点后六位。
#
# 曾尝试在运行器内部用两种方式处理这一情况，两种做法都有问题。
# 擅自将预测数据限制在面板范围内，会让交易标的池决定投资组合，
# 却不把标的池纳入回测标识。调用方在本模块接手回测之前就已对回测规格计算哈希值，
# 因此，缩小范围的预览会拿到完整标的池的回测结果。
# 拒绝运行则会阻止配置合理的预览。例如，CI 中的 `us_firm_characteristics` 测试夹具
# 将仅含 5 个标的的面板与涵盖 20 个标的的预测数据配合使用，
# 拒绝运行曾导致四个笔记本全部失败。
#
# 解决办法是让调用方在计算哈希值之前声明交易标的池。
# `traded_universe_declaration` 根据面板生成声明，
# `build_backtest_spec(traded_universe=...)` 将其写入 `strategy.signal`，后者整体参与
# 哈希计算。`apply_traded_universe` 在运行器中读回声明，据此核对面板，
# 并将预测数据限制在声明的标的池内。如果调用方未作声明，
# 所有行为都与原来一致，因此每个已登记的回测都保留登记时使用的标识。
# 下面的前两组测试分别验证这两方面的行为。
"""A price panel narrower than the predictions is reported, not acted on.

The vectorized path computes `gross_ret = weight *
y_true` from the predictions frame and reads `prices` only for the rebalance
calendar - the same set of decision dates whichever symbols are in the panel. So
a preview taken at a reduced `MAX_SYMBOLS` was the production sweep at the
production cost per backtest: measured on us_firm_characteristics/11_backtest,
32 backtests at 300 symbols and at 3,708 agreed in every column to six decimals.

Two ways of acting on it inside the runner are wrong, and each was tried.
Narrowing the predictions to the panel unasked makes the traded universe decide
the portfolio without entering the backtest identity - the caller hashes its
specification before this module sees the run, so a reduced preview would be
served the full-universe result. Refusing the run stops a preview that is
legitimately configured this way: the CI `us_firm_characteristics` fixture holds
a 5-symbol panel against 20-symbol predictions, and refusing took four notebooks
down.

What closes it is the caller declaring the universe it trades, before it hashes.
`traded_universe_declaration` builds that declaration from the panel and
`build_backtest_spec(traded_universe=...)` puts it in `strategy.signal`, which is
hashed whole; `apply_traded_universe` reads it back in the runner, checks the
panel against it, and narrows the predictions to it. A caller that declares
nothing gets the old behaviour in every respect, which is what leaves every
registered backtest at the identity it was written under - the first two groups
of tests below hold both halves of that.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

SPEC = {
    "version": 2,
    "strategy": {
        "signal": {"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        "rebalance": {"mode": "vectorized", "cadence": "daily", "step": 1},
    },
    "backtest_config": {
        "cash": {"initial": 100_000.0},
        "commission": {"model": "percentage", "rate": 0.0},
        "slippage": {"model": "percentage", "rate": 0.0},
        "account": {"allow_short_selling": False},
    },
}


def _predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1)] * 4,
            "symbol": ["A", "B", "C", "D"],
            "y_score": [0.9, 0.8, 0.7, 0.6],
            "y_true": [0.1, 0.2, 0.3, 0.4],
        }
    )


def _prices(symbols: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1)] * len(symbols),
            "symbol": symbols,
            "close": [100.0] * len(symbols),
        }
    )


def _run(monkeypatch, prices, **kwargs) -> dict:
    # 中文说明
    # 调用 run_backtest 并记录传给向量化执行路径的参数。
    """Call run_backtest and capture what the vectorized path was handed."""
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    captured: dict = {}

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda spec: spec)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def fake_vectorized(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_vectorized", fake_vectorized)

    br.run_backtest(
        "us_firm_characteristics",
        "pred1",
        SPEC,
        prices=prices,
        predictions=_predictions(),
        register=False,
        **kwargs,
    )
    return captured


def test_a_panel_that_cannot_price_the_predictions_says_so(monkeypatch) -> None:
    # 中文说明
    # 缺陷在于，面板已缩小，参数扫描却仍覆盖全部四个标的。
    """The defect: the panel was reduced and the sweep ran over all four names."""
    with pytest.warns(UserWarning) as record:
        captured = _run(monkeypatch, _prices(["A", "C"]))
    message = str(record[0].message)
    assert "2 of which it cannot price" in message
    # 提示中指明哪个参数确实能缩小本阶段的运行范围，读者无需猜测。
    assert "TOP_N_PREDICTIONS" in message
    # 这条提示也不改变回测。调用方已算出的哈希标识对应的是覆盖全部四个标的的参数扫描，
    # 实际运行的正是这项扫描。
    assert captured["predictions"]["symbol"].to_list() == ["A", "B", "C", "D"]


def test_a_covering_panel_is_silent(monkeypatch) -> None:
    # 中文说明
    # 对照情形：当面板覆盖预测数据中的每个标的时，不输出任何提示。
    """The control: nothing is reported when the panel carries every predicted name."""
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        captured = _run(monkeypatch, _prices(["A", "B", "C", "D", "E"]))
    assert captured["predictions"]["symbol"].to_list() == ["A", "B", "C", "D"]
    assert sorted(captured["weights"]["symbol"].to_list()) == ["A", "B"]


def test_a_precomputed_allocation_is_reported_on_too(monkeypatch) -> None:
    # 中文说明
    # 第 19 章的风险参数扫描从同一个预测数据框读取 y_true。
    """The Ch19 risk sweep reads y_true from the same predictions frame."""
    weights = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1)] * 4,
            "symbol": ["A", "B", "C", "D"],
            "weight": [0.25, 0.25, 0.25, 0.25],
        }
    )
    with pytest.warns(UserWarning, match="cannot price"):
        _run(monkeypatch, _prices(["A", "C"]), precomputed_weights=weights)


def test_an_empty_panel_says_nothing() -> None:
    # 中文说明
    # 没有面板不等于将标的数缩减为零。引擎自身的检查会处理这种情况。
    """No panel is not a reduction to zero; the engine's own guards cover it."""
    import warnings as _warnings

    from case_studies.utils.backtest_runner import warn_if_the_panel_does_not_bound_the_universe

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        warn_if_the_panel_does_not_bound_the_universe(
            _predictions(), pl.DataFrame(), case_study="demo", label="fwd_ret_1m"
        )


def test_the_htm_option_path_keeps_its_own_universe(monkeypatch) -> None:
    # 中文说明
    # sp500_options/ret_to_expiry 对价格和预测数据采用不同的索引方式。
    """sp500_options/ret_to_expiry indexes prices and predictions differently."""
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    captured: dict = {}
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda spec: spec)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def fake_htm(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_htm_daily_mtm", fake_htm)
    monkeypatch.setattr(br, "declared_rebalance_step", lambda *_: None)
    br.run_backtest(
        "sp500_options",
        "pred1",
        SPEC,
        prices=_prices(["X"]),
        predictions=_predictions(),
        label="ret_to_expiry",
        register=False,
    )
    assert captured["predictions"]["symbol"].to_list() == ["A", "B", "C", "D"]


def test_the_notebooks_blanket_warning_filter_does_not_hide_it(capsys) -> None:
    # 中文说明
    # 十一个回测笔记本在导入时就忽略警告，但读者仍能看到这条提示。
    #
    # `us_firm_characteristics/11_backtest.py:62` 和另外十个同类笔记本都在首次回测前调用
    # `warnings.filterwarnings("ignore")`，因此，如果只通过警告输出诊断信息，
    # 查看已执行笔记本的读者就看不到它。
    # 本测试断言，在笔记本实际使用的过滤规则下，这条信息仍会显示。
    # 上面测试中的 `pytest.warns` 会安装自己的过滤器，
    # 无法检验这一区别。
    """Eleven backtest notebooks ignore warnings at import; the reader still sees this.

    `us_firm_characteristics/11_backtest.py:62` and ten siblings call
    `warnings.filterwarnings("ignore")` before the first backtest runs, so a
    diagnostic that only warns reaches nobody who reads the executed notebook.
    This asserts the message survives that filter, which is the condition the
    notebook actually runs under - `pytest.warns` in the tests above installs its
    own filter and cannot see the difference.
    """
    import warnings as _warnings

    from case_studies.utils.backtest_runner import warn_if_the_panel_does_not_bound_the_universe

    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore")
        warn_if_the_panel_does_not_bound_the_universe(
            _predictions(), _prices(["A", "B"]), case_study="filtered", label="fwd_ret_1m"
        )
    assert "cannot price" in capsys.readouterr().out


def test_a_sweep_over_one_prediction_set_says_it_once(capsys) -> None:
    # 中文说明
    # 扫描十二种方案时，会针对同一个面板调用 `run_backtest` 十二次。
    #
    # 每次调用收到的面板和预测数据都相同。如果同一条诊断信息重复十二次，
    # 就会淹没该单元格中的其他输出。这里的案例研究名称与本文件中
    # 其他所有测试使用的名称都不同，因此统计的只是本次循环输出的信息，
    # 不会计入先前测试已经输出的提示。
    """A twelve-scheme sweep calls `run_backtest` twelve times over one panel.

    Each call sees the same panel and the same predictions, so twelve copies of
    one diagnostic would bury the cell output it is printed into. The case study
    name here is distinct from every other test in this file, so what is counted
    is this loop and not a report some earlier test already made.
    """
    import warnings as _warnings

    from case_studies.utils.backtest_runner import warn_if_the_panel_does_not_bound_the_universe

    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore")
        for _ in range(12):
            warn_if_the_panel_does_not_bound_the_universe(
                _predictions(), _prices(["A", "B"]), case_study="swept", label="fwd_ret_1m"
            )
    assert capsys.readouterr().out.count("cannot price") == 1


# ---------------------------------------------------------------------------
# 标的池声明：缩小范围的回测声明了什么，以及这项声明如何影响回测。
# ---------------------------------------------------------------------------


def _declaration(symbols: list[str]) -> dict:
    from case_studies.utils.backtest_presets import traded_universe_declaration

    return traded_universe_declaration(_prices(symbols))


def _declared_spec(symbols: list[str]) -> dict:
    from copy import deepcopy

    spec = deepcopy(SPEC)
    spec["strategy"]["signal"]["traded_universe"] = _declaration(symbols)
    return spec


def test_a_declared_universe_narrows_the_run_to_the_panel(monkeypatch) -> None:
    # 中文说明
    # 缩减确实生效：只有两个标的有价格，交易的也只有这两个标的，而非全部四个。
    """The reduction reduces: two names priced, two names traded, not four."""
    import warnings as _warnings
    from copy import deepcopy

    import case_studies.utils.backtest_runner as br

    spec = _declared_spec(["A", "C"])
    captured: dict = {}
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)
    import case_studies.utils.conformal as conformal

    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda s: s)

    def fake_vectorized(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_vectorized", fake_vectorized)
    with _warnings.catch_warnings():
        # 警告也随之消失，因为面板现在确实限定了回测范围。
        # 如果保留警告，读者反而会在缩减刚刚生效时误以为它没有效果。
        _warnings.simplefilter("error", UserWarning)
        br.run_backtest(
            "us_firm_characteristics",
            "pred1",
            deepcopy(spec),
            prices=_prices(["A", "C"]),
            predictions=_predictions(),
            register=False,
        )
    assert captured["predictions"]["symbol"].to_list() == ["A", "C"]


def test_a_reduced_run_does_not_hash_like_the_full_run() -> None:
    # 中文说明
    # 这里验证回测标识。如果标识不变，缩小范围的回测就会拿到完整回测的结果。
    """The identity half. Without this the reduced run is served the full run's result."""
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    full = backtest_hash_from_parts("pred1", SPEC)
    reduced = backtest_hash_from_parts("pred1", _declared_spec(["A", "C"]))
    assert full != reduced


def test_two_universes_of_the_same_size_do_not_hash_alike() -> None:
    # 中文说明
    # 仅凭标的数量无法确定标的池：{A, C} 和 {A, D} 是不同的投资组合。
    """A symbol count is not a universe: {A, C} and {A, D} are different portfolios."""
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    assert _declaration(["A", "C"])["n_symbols"] == _declaration(["A", "D"])["n_symbols"] == 2
    assert backtest_hash_from_parts("pred1", _declared_spec(["A", "C"])) != (
        backtest_hash_from_parts("pred1", _declared_spec(["A", "D"]))
    )


def test_a_full_run_hashes_exactly_as_it_did_before() -> None:
    # 中文说明
    # 这里验证兼容性，也说明为何只有调用方明确要求时才写入这个键。
    #
    # `build_backtest_spec(traded_universe=None)` 生成的回测规格必须与引入该参数前
    # 完全相同，否则全部 21,117 个已登记回测的标识都会改变，
    # 每次参数扫描都得从头计算。
    """The compatibility half, and the reason the key is emitted only on request.

    `build_backtest_spec(traded_universe=None)` must produce the spec it produced before the
    parameter existed, or all 21,117 registered backtests re-key and every sweep recomputes
    from scratch.
    """
    from copy import deepcopy

    import case_studies.utils.backtest_loaders as bl
    from case_studies.utils.backtest_presets import build_backtest_spec
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    config = bl.get_backtest_config("us_firm_characteristics")
    prices = _prices(["A", "B", "C", "D"])
    kwargs = dict(
        prices=prices,
        prediction_hash="pred1",
        initial_cash=100_000.0,
        signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        label=config.primary_label,
    )
    without = build_backtest_spec("us_firm_characteristics", config, **deepcopy(kwargs))
    explicit_none = build_backtest_spec(
        "us_firm_characteristics", config, traded_universe=None, **deepcopy(kwargs)
    )
    declared = build_backtest_spec(
        "us_firm_characteristics",
        config,
        traded_universe=_declaration(["A", "C"]),
        **deepcopy(kwargs),
    )
    assert "traded_universe" not in without["strategy"]["signal"]
    assert backtest_hash_from_parts("pred1", without) == backtest_hash_from_parts(
        "pred1", explicit_none
    )
    assert backtest_hash_from_parts("pred1", without) != backtest_hash_from_parts("pred1", declared)


def test_a_panel_that_is_not_the_declared_universe_stops_the_run() -> None:
    # 中文说明
    # 运行器会对照面板核验声明，不会直接采信。
    #
    # 设置这个键是为了防止将一个投资组合登记在另一个组合的标识下，
    # 因此，如果回测规格与面板不一致，运行器就会拒绝运行。
    """The declaration is checked against the panel, not trusted.

    Registering a portfolio under an identity that describes a different one is the failure
    the key exists to prevent, so a spec and a panel that disagree is a refusal.
    """
    from case_studies.utils.backtest_runner import apply_traded_universe

    signal = {"traded_universe": _declaration(["A", "C"])}
    with pytest.raises(ValueError, match="not the universe this spec declares"):
        apply_traded_universe(
            _predictions(), _prices(["A", "D"]), signal, case_study="us_firm_characteristics"
        )


def test_no_declaration_leaves_the_predictions_alone() -> None:
    from case_studies.utils.backtest_runner import apply_traded_universe

    for signal in ({}, None, {"method": "equal_weight_top_k"}):
        out = apply_traded_universe(
            _predictions(), _prices(["A", "C"]), signal, case_study="us_firm_characteristics"
        )
        assert out["symbol"].to_list() == ["A", "B", "C", "D"]


def test_every_notebook_that_reduces_its_panel_declares_what_it_trades() -> None:
    # 中文说明
    # 这项检查覆盖所有回测笔记本，防止新增笔记本再次引入这一问题。
    #
    # 如果笔记本将 `MAX_SYMBOLS` 传给价格加载器，随后对回测规格计算哈希值，
    # 就必须声明这份规格适用于哪个标的池。检查直接读取源代码，无需维护笔记本清单，
    # 因而不会因清单悄然过时而漏检。
    """The fleet-wide statement, so a new backtest notebook cannot reintroduce this.

    A notebook that passes `MAX_SYMBOLS` to a price loader and then hashes a specification
    has to say which universe that specification is for. Reading the source rather than
    keeping a list is what stops this going stale silently.
    """
    import re
    from pathlib import Path

    from utils.paths import REPO_ROOT

    missing = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        text = path.read_text()
        if "max_symbols=MAX_SYMBOLS" not in text or "build_backtest_spec(" not in text:
            continue
        n_calls = len(re.findall(r"build_backtest_spec\(", text))
        n_declared = len(re.findall(r"traded_universe=", text))
        if n_declared < n_calls:
            missing.append(f"{path.parent.name}/{path.stem}: {n_declared} of {n_calls} calls")
    assert not missing, (
        "backtest specs built from a reducible panel with no universe declared: " + str(missing)
    )


def test_the_reduced_and_the_full_run_now_disagree(monkeypatch) -> None:
    # 中文说明
    # 这个问题一直保留为未解决状态，直到能单独测出缩减回测范围的效果。
    #
    # 原有复现记录用于回测的预测数据本身就是在缩小标的范围后生成的，
    # 因此无法分辨回测范围缩小究竟是 `MAX_SYMBOLS` 的作用，还是因为
    # 预测数据原本就只覆盖较少的标的。这里用覆盖四个标的的同一组预测数据，
    # 沿实际的向量化执行路径回测两次：一次使用完整面板，另一次使用回测规格中声明的
    # 双标的面板。`top_k=2` 从完整横截面中选出 A 和 B，
    # 从声明的横截面中选出 C 和 D，因此两次回测持有不同的投资组合，
    # 得到不同的收益率。这正是 `MAX_SYMBOLS` 本应实现却未能实现的效果。
    """The isolating measurement this issue was left open for.

    Its recorded reproduction backtested predictions that were themselves produced at the
    reduced width, so it could not separate `MAX_SYMBOLS` reducing the backtest from the
    predictions already being narrow. Here one prediction set over four names is backtested
    twice through the real vectorized path: once against the full panel and once against a
    two-name panel the spec declares. `top_k=2` picks A and B from the full cross-section
    and C and D from the declared one, so the two runs hold different portfolios and report
    different returns - which is what `MAX_SYMBOLS` was supposed to do and did not.
    """
    from copy import deepcopy

    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda s: s)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def run(spec, panel):
        return br.run_backtest(
            "us_firm_characteristics",
            "pred1",
            deepcopy(spec),
            prices=_prices(panel),
            predictions=_predictions(),
            label="fwd_ret_21d",
            register=False,
        )

    full = run(SPEC, ["A", "B", "C", "D"])
    reduced = run(_declared_spec(["C", "D"]), ["C", "D"])

    full_ret = full.daily_returns["daily_return"].to_list()
    reduced_ret = reduced.daily_returns["daily_return"].to_list()
    # A/B 的 y_true 分别为 0.1/0.2，C/D 的对应值分别为 0.3/0.4，因此两个组合的收益率不可能相同。
    assert full_ret != reduced_ret, (full_ret, reduced_ret)
    assert sorted(full.weights["symbol"].to_list()) == ["A", "B"]
    assert sorted(reduced.weights["symbol"].to_list()) == ["C", "D"]
    # `register=False` 不返回哈希值，因此这里根据两次回测各自采用的规格来验证标识。
    # 调用方在决定跳过哪些回测之前，计算哈希值所用的正是这两份规格。
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    assert backtest_hash_from_parts("pred1", SPEC) != backtest_hash_from_parts(
        "pred1", _declared_spec(["C", "D"])
    )


# ---------------------------------------------------------------------------
# 标识不同意味着两种回测现在可以并存，因此任何下游环节
# 都不得将二者放在一起排名。
# ---------------------------------------------------------------------------


def test_precomputed_and_ordinary_execution_agree_on_a_reduced_book(monkeypatch) -> None:
    # 中文说明
    # 第 19 章的风险参数扫描使用预先算好的权重，跳过权重构建步骤。
    #
    # 两条执行路径都必须在同一个环节缩小标的范围，即在排名之前。
    # 等权重算好后再筛选，操作不同，结果也更差：在完整横截面上，`top_k=2`
    # 选出 A 和 B，各占一半权重。此时剔除 B，就会有一半资金留作现金，
    # 导致叠加策略与其基础策略持有不同的投资组合，却共用一个标识。
    # 先缩小标的范围，则会选出 A 和 C，各占一半权重，
    # 这与常规执行路径的做法一致。
    """The Ch19 risk sweep brings its own weights and skips weight construction.

    Both paths have to narrow at the same point, and that point is before ranking. Narrowing
    the finished weights instead is a different operation and a worse one: `top_k=2` over the
    full cross-section picks A and B at half each, and dropping B from that leaves a book half
    in cash - an overlay holding a different portfolio from its own parent, under one
    identity. Narrowing first picks A and C at half each, which is what ordinary execution
    does.
    """
    from copy import deepcopy

    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    spec = _declared_spec(["A", "C"])
    prices = _prices(["A", "C"])

    precomputed = br.precompute_weights(
        _predictions(), deepcopy(spec), prices, case_study="us_firm_characteristics"
    )

    captured: dict = {}
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda s: s)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def fake_vectorized(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_vectorized", fake_vectorized)
    br.run_backtest(
        "us_firm_characteristics",
        "pred1",
        deepcopy(spec),
        prices=prices,
        predictions=_predictions(),
        register=False,
    )
    ordinary = captured["weights"]

    key = ["timestamp", "symbol"]
    assert sorted(precomputed["symbol"].to_list()) == ["A", "C"]
    assert (
        precomputed.sort(key)
        .select(key + ["weight"])
        .equals(ordinary.sort(key).select(key + ["weight"]))
    ), (precomputed.sort(key).to_dicts(), ordinary.sort(key).to_dicts())
    # 检查资金是否全部投入，就能发现先分配权重、后缩小标的范围的问题。
    assert precomputed["weight"].sum() == pytest.approx(ordinary["weight"].sum())


def test_a_reduced_run_is_refused_on_the_canonical_tier() -> None:
    # 中文说明
    # 通过禁止两类回测在同一注册表中并存，可以免去事后过滤。
    #
    # 缩小范围的回测现在有了独立的回测标识。过去它会被视为已完成而跳过；有了独立标识，如果允许两类回测写入同一注册表，它就会在完整回测的记录旁另占一行。下游环节都不区分两者。`resolve_best_predictions` 在同一组预测的所有回测中取 MAX(sharpe)，`resolve_best_backtest_runs` 则取某一阶段的最高夏普比率。这样，仅在少数标的上取得的夏普比率就可能让一项配置优先于在整个面板上评估的另一项配置入选。
    #
    # 在那十个调用点进行过滤，没有一个默认选项能适用于所有场景。正式注册表应当排除缩小范围的回测记录，但这会清空预览工作区，因为其中每条记录都来自缩小范围的回测。因此，两类回测不得进入同一注册表。缩小范围的回测属于预览运行，每个依据可缩减面板生成回测规格并计算哈希值的笔记本都明确规定了这一点。`canonically_refused_parameters` 从源代码中读取这条拒绝规则，因此正式运行的测试夹具在处理参数时会移除该参数名，无需为此抛出异常。
    """Coexistence is made impossible rather than filtered for.

    A reduced run now has a backtest identity of its own, so where it used to be skipped as
    already-done it would register a row beside the full one. Nothing downstream distinguishes
    them: `resolve_best_predictions` takes MAX(sharpe) over every backtest of a prediction and
    `resolve_best_backtest_runs` the top Sharpe at a stage, and a Sharpe earned over a handful
    of names would advance a configuration ahead of one earned over the whole panel.

    Filtering at those ten call sites cannot have one right default - excluding reduced rows is
    correct for the canonical registry and empties a preview workspace, where every row is
    reduced. So the two are never allowed into one registry instead: a reduced run is a preview
    run, and every notebook that hashes a specification off a reducible panel says so. The
    refusal is read out of the source by `canonically_refused_parameters`, which is what makes
    the canonical fixture path drop the name rather than raise on it.
    """
    import re
    from pathlib import Path

    from tests.pm_helpers import canonically_refused_parameters
    from utils.paths import REPO_ROOT

    missing = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        text = path.read_text()
        if "max_symbols=MAX_SYMBOLS" not in text or "build_backtest_spec(" not in text:
            continue
        if "MAX_SYMBOLS" not in canonically_refused_parameters(path):
            missing.append(f"{path.parent.name}/{path.stem}")
        n_calls = len(re.findall(r"build_backtest_spec\(", text))
        if len(re.findall(r"traded_universe=", text)) < n_calls:
            missing.append(f"{path.parent.name}/{path.stem} (undeclared universe)")
    assert not missing, (
        "these hash a specification off a reducible panel without refusing the reduction "
        f"canonically, so a reduced row could reach the canonical registry: {missing}"
    )


def test_the_refusal_runs_after_papermill_injects_its_overrides() -> None:
    # 中文说明
    # 将拒绝条件写在参数单元格中，检查读到的就是默认值，永远不会触发。
    #
    # Papermill 将注入值放在带标记的参数单元格之后，紧接着另起一个单元格。因此，
    # 写在参数单元格内的检查读到的是上方直接赋予的默认值 `MAX_SYMBOLS = 0`。
    # 即使正式运行传入非零值，也会直接通过检查，随后针对正式注册表执行缩小范围的参数扫描。
    # 刚加入拒绝条件时，`nasdaq100_microstructure/17_costs` 就出现过这种情况。
    # 只检查条件是否存在，发现不了这个问题。
    # 本测试检查的是条件所在的位置。
    """A refusal in the parameters cell reads the defaults and never fires.

    Papermill puts the injected values in a cell immediately after the tagged one, so a
    guard placed inside that cell evaluates `MAX_SYMBOLS = 0` - the literal above it - and a
    canonical run supplying a nonzero value walks straight past it into a reduced sweep
    against the canonical registry. That is what `nasdaq100_microstructure/17_costs` did when
    the refusal was first added, and a check that only reads whether the condition exists
    cannot see it. This reads where it is.
    """
    from pathlib import Path

    from tests.pm_helpers import PARAMETERS_CELL_MARKER, _percent_cell_bounds
    from utils.paths import REPO_ROOT

    too_early = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        source = path.read_text()
        if 'EXECUTION_TIER == "canonical" and MAX_SYMBOLS' not in source:
            continue
        cells = _percent_cell_bounds(source)
        tagged = [
            (first, last) for header, first, last in cells if PARAMETERS_CELL_MARKER in header
        ]
        assert tagged, f"{path}: refuses MAX_SYMBOLS but declares no parameters cell"
        first, last = tagged[0]
        guard_line = next(
            i
            for i, line in enumerate(source.splitlines(), start=1)
            if 'EXECUTION_TIER == "canonical" and MAX_SYMBOLS' in line
        )
        if first <= guard_line <= last:
            too_early.append(f"{path.parent.name}/{path.stem}:{guard_line}")
    assert not too_early, (
        "these refuse a reduced canonical run from inside the parameters cell, which papermill "
        f"overwrites after: the guard reads the default and never fires: {too_early}"
    )


# `ensure_backtest_spec` 将上一阶段传下来的回测规格规范化，而不新建规格。
# 它原先没有 `traded_universe` 参数，因此，这条路径上有 21 个调用点虽然缩小了面板，
# 包括所有 `*_holdout_backtest`，以及多个案例研究中的 `16_risk_management` 和 `17_costs`，
# 却都无法将缩减后的范围传递给 `backtest_hash`。
# 下面的四项测试与上面的
# `build_backtest_spec` 测试组验证相同的两点：声明标的池会得到独立的标识，
# 不作声明时，生成的规格则与引入该参数前逐字节一致。


def _ensure_kwargs() -> dict:
    return dict(
        prices=_prices(["A", "B", "C", "D"]),
        prediction_hash="pred1",
        initial_cash=100_000.0,
    )


def _ensure(strategy_spec: dict, **kwargs) -> dict:
    import case_studies.utils.backtest_loaders as bl
    from case_studies.utils.backtest_presets import ensure_backtest_spec

    config = bl.get_backtest_config("us_firm_characteristics")
    return ensure_backtest_spec(
        "us_firm_characteristics", config, strategy_spec, **_ensure_kwargs(), **kwargs
    )


def test_a_carried_forward_spec_can_declare_the_universe_it_trades() -> None:
    # 中文说明
    # 在留出集回测路径中，回测规格已经符合规范格式，因此走直接传递分支。
    """The holdout path: the spec is already canonical, so it takes the passthrough branch."""
    from copy import deepcopy

    from case_studies.utils.registry.specs import backtest_hash_from_parts

    without = _ensure(deepcopy(SPEC))
    declared = _ensure(deepcopy(SPEC), traded_universe=_declaration(["A", "C"]))

    assert "traded_universe" not in without["strategy"]["signal"]
    assert declared["strategy"]["signal"]["traded_universe"] == _declaration(["A", "C"])
    assert backtest_hash_from_parts("pred1", without) != backtest_hash_from_parts("pred1", declared)


def test_a_projected_spec_can_declare_the_universe_it_trades() -> None:
    # 中文说明
    # 另一个分支将扁平的 strategy_spec 映射到标准回测规格的外层结构中。
    """The other branch: a flat strategy_spec projected into the canonical envelope."""
    flat = {
        "signal": {"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        "execution": {"mode": "vectorized", "cadence": "daily", "step": 1},
    }
    from copy import deepcopy

    from case_studies.utils.registry.specs import backtest_hash_from_parts

    without = _ensure(deepcopy(flat))
    declared = _ensure(deepcopy(flat), traded_universe=_declaration(["A", "C"]))

    assert "traded_universe" not in without["strategy"]["signal"]
    assert declared["strategy"]["signal"]["traded_universe"] == _declaration(["A", "C"])
    assert backtest_hash_from_parts("pred1", without) != backtest_hash_from_parts("pred1", declared)


def test_ensure_backtest_spec_declaring_nothing_is_what_it_was() -> None:
    # 中文说明
    # 这里验证兼容性。现有的 21 个调用点都不传入该参数，其回测标识必须保持不变。
    """The compatibility half. All 21 existing call sites pass nothing and must not re-key."""
    from copy import deepcopy

    from case_studies.utils.backtest_presets import serializable_backtest_spec
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    without = _ensure(deepcopy(SPEC))
    explicit_none = _ensure(deepcopy(SPEC), traded_universe=None)

    assert serializable_backtest_spec(without) == serializable_backtest_spec(explicit_none)
    assert backtest_hash_from_parts("pred1", without) == backtest_hash_from_parts(
        "pred1", explicit_none
    )


def test_two_universes_of_the_same_size_do_not_hash_alike_on_this_path() -> None:
    # 中文说明
    # 哈希摘要的计算包含标的列表，因此 {A, C} 和 {A, D} 对应两个不同的投资组合。
    """The digest covers the symbol list, so {A, C} and {A, D} are two different portfolios."""
    from copy import deepcopy

    from case_studies.utils.registry.specs import backtest_hash_from_parts

    ac = _ensure(deepcopy(SPEC), traded_universe=_declaration(["A", "C"]))
    ad = _ensure(deepcopy(SPEC), traded_universe=_declaration(["A", "D"]))
    assert backtest_hash_from_parts("pred1", ac) != backtest_hash_from_parts("pred1", ad)
