# 中文说明
# `us_equities_panel` 的阶段 04 输出的值一经生成就不能再变。
#
# 笔记本中需要拟合的两种变换，即 Wasserstein 市场状态聚类和个股 GARCH 波动率，都由 `walk_forward_feature` 驱动。因此，每个交易日的特征值取决于该日之前的历史数据，以及严格早于该日估计出的参数。单看输出文件无法验证这两点：使用未来数据拟合出的值与未使用未来数据的值看起来并无区别，文件也没有记录估计窗口。因此，这里用合成序列检验二者唯一可观察的区别，即后续观测到来时，先前的值是否会改变。
#
# 这些函数直接从笔记本源码中提取，不另行实现。如果复制一份逻辑，即使笔记本后来偏离了这份副本，测试仍会通过。
"""`us_equities_panel` stage 04 emits a value that cannot move once it is emitted.

The notebook's two fitted transforms - the Wasserstein regime clustering and the per-stock
GARCH volatility - are driven by `walk_forward_feature`, so a value at a session is a
function of that session's own past and of parameters estimated strictly earlier. Neither
property is visible in the artifact: a value fitted on its own future looks exactly like one
that was not, and the file records no estimation window. So it is checked here, on synthetic
series, by the only thing that distinguishes them - whether a value moves when later
observations arrive.

The functions are pulled out of the notebook source rather than reimplemented. A copy of the
logic would pass while the notebook drifted away from it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from case_studies.utils.temporal import (
    fit_wasserstein_kmeans,
    garch11_conditional_volatility,
    lift_stream,
    refit_boundaries,
    walk_forward_feature,
    wasserstein_distance_1d,
)

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "case_studies"
    / "us_equities_panel"
    / "04_model_based_features.py"
)

SETUP = (
    Path(__file__).resolve().parents[1]
    / "case_studies"
    / "us_equities_panel"
    / "config"
    / "setup.yaml"
)

# 这里复写了 `config/setup.yaml` 中声明的拟合计划。修改该文件应当改变笔记本的拟合安排，但不应改变特征值的因果性。本模块断言的是后者，因此这里直接写出这些数值，而不从文件读取。
REGIME = dict(window=21, overlap=5, n_clusters=2, burnin=756, refit_every=63)
GARCH = dict(burnin=504, refit_every=63)


def _garch_kwargs() -> dict:
    # 中文说明
    # 笔记本构造的 `arch_model` 关键字参数，取值与笔记本读取的值相同。
    #
    # *键名*直接从笔记本解析，而不在这里另写一遍，因为这些键是结构上的依赖，并非本模块要检验的数值。笔记本的拟合闭包按键读取 `GARCH_KW`，因此如果测试桩漏掉它用到的某个键，便会在向前滚动过程中触发 `KeyError`。`walk_forward_feature` 按 `on_fit_error="skip"` 的设置逐块拟合，因此会吞掉这个异常，整个滚动过程没有任何输出。直到两条断言之后，才会报出“较短的滚动过程没有输出波动率”，既未指出缺少哪个键，也未指明涉及哪个笔记本。
    #
    # 笔记本新增 `o` 时，手动复写键名就造成了上述问题。直接解析键名可确保列表不再与笔记本脱节。参数值来自笔记本读取的配置声明，因此测试桩会按案例研究声明的模型规格进行拟合。
    #
    # 这里不对声明的模型规格是否恰当做断言，只验证测试桩与笔记本的调用参数一致。实际修改配置进行检验时，在 `o: 1` 下，这里的六项测试仍有五项通过。第六项失败是因为在本模块的合成序列上，二十四次 GJR 拟合中有两次未收敛而被跳过。这表明笔记本正确拒绝了未收敛的拟合，并非已有特征值发生了变化。
    """The `arch_model` keywords the notebook builds, with the values it would read.

    The *keys* are parsed from the notebook rather than restated, because they are a structural
    dependency rather than a value this module reasons about: the notebook's fit closure reads
    `GARCH_KW` by key, so a key it consumes and this stub omits raises `KeyError` inside the
    walk. `walk_forward_feature` runs the per-block fit under `on_fit_error="skip"`, so that
    exception is swallowed, the walk emits nothing, and the failure surfaces two assertions
    later as "the shorter walk emitted no volatility" - naming neither the key nor the notebook.

    Restating the keys is what produced exactly that, when the notebook gained `o`. Parsing them
    means the list cannot drift again. The values come from the declaration the notebook reads,
    so the stub fits the specification the case study declares.

    This asserts nothing about whether the declared specification is the right one; what it
    establishes is that the stub and the notebook agree on the call. Measured by flipping the
    declaration: under `o: 1` five of the six tests here still pass, and the sixth fails because
    two of twenty-four GJR fits do not converge on this module's synthetic series and are skipped,
    which is the notebook's convergence rejection working rather than a value moving.
    """
    declared = yaml.safe_load(SETUP.read_text())["model_based"]["garch"]
    assignment = next(
        node
        for node in ast.parse(NOTEBOOK.read_text()).body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "GARCH_KW" for target in node.targets)
    )
    if not isinstance(assignment.value, ast.Dict):
        raise AssertionError(
            f"{NOTEBOOK.name} no longer builds GARCH_KW as a dict literal, so its keys cannot "
            "be read; update this helper alongside the notebook"
        )
    keys = [key.value for key in assignment.value.keys if isinstance(key, ast.Constant)]
    missing = [key for key in keys if key not in declared]
    if missing:
        raise AssertionError(
            f"{NOTEBOOK.name} passes {missing} to arch_model and "
            "config/setup.yaml::model_based.garch declares no such key"
        )
    return {key: declared[key] for key in keys}


# 这里只列出笔记本用来组合计算流程的函数，不包括它导入的函数。Wasserstein 估计器已移入 `case_studies.utils.temporal`，与 HMM 辅助函数放在一起，因此下方沿用 `walk_forward_feature` 和 `garch11_conditional_volatility` 已有的注入方式来注入它。这些测试检验的是，计算一个值时是否读取了它之前的交易日数据。这一性质取决于笔记本构造的向前滚动流程，而非它调用的估计器。
DEFINITIONS = (
    "fit_regime_centroids",
    "assign_regime_features",
    "garch_walk",
)


def _load(arch_model) -> dict:
    # 中文说明
    # 在由测试桩提供全局名称的环境中执行笔记本的变换函数定义。
    """The notebook's transform definitions, executed against a stub of its globals."""
    body = [
        node
        for node in ast.parse(NOTEBOOK.read_text()).body
        if getattr(node, "name", None) in DEFINITIONS
    ]
    missing = set(DEFINITIONS) - {node.name for node in body}
    assert not missing, f"{NOTEBOOK.name} no longer defines {sorted(missing)}"

    namespace = {
        "np": np,
        "dataclass": dataclass,
        "arch_model": arch_model,
        "walk_forward_feature": walk_forward_feature,
        "garch11_conditional_volatility": garch11_conditional_volatility,
        "lift_stream": lift_stream,
        "fit_wasserstein_kmeans": fit_wasserstein_kmeans,
        "wasserstein_distance_1d": wasserstein_distance_1d,
        "FloatArray": np.ndarray,
        "IntArray": np.ndarray,
        "WASSERSTEIN_WINDOW": REGIME["window"],
        "WASSERSTEIN_OVERLAP": REGIME["overlap"],
        "N_CLUSTERS": REGIME["n_clusters"],
        "SEED": 42,
        "GARCH_KW": _garch_kwargs(),
        "GARCH_BURNIN": GARCH["burnin"],
        "GARCH_REFIT_EVERY": GARCH["refit_every"],
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def notebook_functions() -> dict:
    return _load(pytest.importorskip("arch").arch_model)


@pytest.fixture(scope="module")
def returns() -> np.ndarray:
    # 中文说明
    # 两千个日收益率观测值，方差在序列的三分之二处发生突变。
    #
    # 正是这次突变使测试有机会检出错误。在同方差序列上，后续观测几乎不会改变重新拟合的结果，因此即使一种实现泄露了未来信息，另一种遵循因果顺序，两者的结果也能一致到小数点后好几位。
    """Two thousand daily returns with a variance break two-thirds of the way through.

    The break is what makes the test able to fail: on a homoskedastic series a later
    observation barely moves a refit, so a leaky implementation and a causal one agree to
    several decimals.
    """
    rng = np.random.default_rng(0)
    return np.concatenate([rng.normal(0.0005, 0.008, 1200), rng.normal(-0.001, 0.02, 800)])


def _sessions(n: int) -> list:
    # 中文说明
    # 每行对应一个交易日，交易日严格递增。
    #
    # `walk_forward_feature` 要求满足这一条件，且不能仅凭数组就认定条件成立。单看一个形状为 `(n_obs, n_features)` 的数据块，无法区分数据框是否已排序，也无法区分单个实体的序列和两个实体拼接而成的序列。
    """One strictly increasing session per row.

    `walk_forward_feature` requires this and will not take the array's word for it: a
    bare `(n_obs, n_features)` block cannot tell a sorted frame from an unsorted one,
    nor one entity's series from two concatenated.
    """
    return [date(2015, 1, 1) + timedelta(days=i) for i in range(n)]


def _regime_walk(functions: dict, series: np.ndarray, freeze_after: int) -> np.ndarray:
    return walk_forward_feature(
        series.reshape(-1, 1),
        timestamps=_sessions(len(series)),
        burnin=REGIME["burnin"],
        refit_every=REGIME["refit_every"],
        fit=functions["fit_regime_centroids"],
        apply=functions["assign_regime_features"],
        n_features=5,
        freeze_after=freeze_after,
    )


def test_regime_values_do_not_move_when_later_sessions_arrive(notebook_functions, returns):
    full = _regime_walk(notebook_functions, returns, len(returns))
    short = _regime_walk(notebook_functions, returns[:1500], 1500)

    emitted = ~np.isnan(short[:, 1])
    assert emitted.sum() > 0, "the shorter walk emitted no regime value to compare"
    np.testing.assert_array_equal(
        full[:1500][emitted],
        short[emitted],
        err_msg="a regime value moved when 500 later sessions were appended",
    )


def test_a_regime_value_reads_the_sessions_before_it_and_no_others(notebook_functions, returns):
    centroids = notebook_functions["fit_regime_centroids"](returns[:900].reshape(-1, 1))
    assign = notebook_functions["assign_regime_features"]

    base = assign(centroids, returns[:1000].reshape(-1, 1))
    poked = returns[:1000].copy()
    poked[900] += 0.5
    after = assign(centroids, poked.reshape(-1, 1))

    np.testing.assert_array_equal(
        base[:901], after[:901], err_msg="session 900 reached a value dated at or before it"
    )
    assert not np.allclose(base[901], after[901]), (
        "session 900 did not reach the value at 901, so the window is not the one declared"
    )


def test_volatility_values_do_not_move_when_later_sessions_arrive(notebook_functions, returns):
    walk = notebook_functions["garch_walk"]
    percent = returns * 100

    _, full, fits = walk(("TEST", percent, len(returns), _sessions(len(percent))))
    _, short, _ = walk(("TEST", percent[:1500], 1500, _sessions(1500)))

    emitted = ~np.isnan(short)
    assert emitted.sum() > 0, "the shorter walk emitted no volatility to compare"
    np.testing.assert_array_equal(
        full[:1500][emitted],
        short[emitted],
        err_msg="a conditional volatility moved when 500 later sessions were appended",
    )
    assert np.all(full[~np.isnan(full)] > 0), "a conditional volatility left the positive reals"
    assert np.all(np.isnan(full[: GARCH["burnin"]])), "a value was emitted inside the burn-in"
    assert len(fits) == len(
        refit_boundaries(len(returns), GARCH["burnin"], GARCH["refit_every"])
    ), f"{len(fits)} estimations against the declared schedule"


def test_freezing_stops_estimation_without_stopping_emission(notebook_functions, returns):
    walk = notebook_functions["garch_walk"]
    percent = returns * 100

    _, unfrozen, all_fits = walk(("TEST", percent, len(returns), _sessions(len(percent))))
    _, frozen, frozen_fits = walk(("TEST", percent, 1500, _sessions(len(percent))))

    assert len(frozen_fits) < len(all_fits), "freezing stopped no estimation"
    assert max(fit["fit_end"] for fit in frozen_fits) <= 1500, (
        "an estimation read observations past the freeze point"
    )
    assert not np.isnan(frozen[-1]), (
        "freezing stopped emission as well as estimation; the holdout would carry no value"
    )


def test_a_fit_the_optimizer_did_not_converge_on_is_not_an_estimate(returns):
    # 中文说明
    # 无论优化搜索是否成功，`arch` 都会返回结果，未收敛时也只发出警告。
    #
    # `show_warning=False` 会屏蔽警告，因此如果不显式检查，就会拿优化器尚未收敛时得到的参数向量向前滤波，并将算出的特征值写入输出文件。正确做法必须是让该数据块保持为空。
    #
    # 测试桩提供的是一个*可用*的结果，访问它时不会抛出异常。如果测试桩抛出异常，`on_fit_error="skip"` 就会捕获它，留下的恰好是下方断言要求的空拟合列表和 NaN 值。这样即使删掉收敛性检查，测试也会通过。这里的测试桩给出的系数完全可以用于向前滤波，同时会记录读取过的每个字段。因此，只有收敛性检查本身才能让整个滚动过程没有输出。
    """`arch` returns a result whatever the search did, and only warns.

    `show_warning=False` swallows the warning, so without an explicit check a parameter
    vector the optimizer never converged on would be filtered forward and written to the
    artifact as a feature value. What must happen instead is that the block is left empty.

    The stub is a *usable* result rather than one that raises on access: a stub that raised
    would be caught by `on_fit_error="skip"` and leave exactly the empty fits and NaN values
    asserted below, so the test would pass with the convergence check deleted. This one
    yields coefficients that would filter forward perfectly well, and records every field
    read, so the only thing that can produce an empty walk is the check itself.
    """
    read: list[str] = []

    class _Volatility:
        @staticmethod
        def backcast(resid):
            read.append("backcast")
            return 1.0

    class _Model:
        volatility = _Volatility()

    class _Unconverged:
        convergence_flag = 1

        @property
        def params(self):
            read.append("params")
            return {"mu": 0.0, "omega": 0.1, "alpha[1]": 0.05, "beta[1]": 0.9}

        @property
        def resid(self):
            read.append("resid")
            return np.zeros(10)

        @property
        def model(self):
            read.append("model")
            return _Model()

    class _ArchModel:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, **kwargs):
            return _Unconverged()

    functions = _load(_ArchModel)
    _, values, fits = functions["garch_walk"](
        ("TEST", returns * 100, len(returns), _sessions(len(returns)))
    )

    assert fits == [], "a non-converged fit was recorded as an estimation"
    assert np.all(np.isnan(values)), "a non-converged fit produced a feature value"
    assert read == [], f"a non-converged result was read for {read}"


def test_every_payload_consumer_takes_what_the_producer_builds():
    # 中文说明
    # GARCH 的载荷在一处构造，在多处解包。
    #
    # `garch_walk` 接受一个元组，上面的测试直接调用它，因此这里没有测试覆盖构造这些元组的模块级循环，也没有覆盖读回元组并统计计划拟合次数的逻辑。`timestamps` 成为必需参数、载荷增加了第四个元素后，`_scheduled_blocks` 推导式仍按三个元素解包。于是，只要载荷列表非空，就会在拟合任何一只股票之前触发 `ValueError: too many values to unpack`，而当时没有一项测试发现这个问题。
    #
    # 这与当时正在修复的缺陷属于同一类：生成端发生了变化，使用端却没有跟上。这里采用静态检查，因为该循环需要有面板数据才能运行。
    #
    # 两类使用端都要检查：一类是读回 `payloads` 的推导式，另一类是自行构造元组的调用点。市场层面的滚动计算就是后一种，它在进程池外运行。
    """The GARCH payload is built in one place and unpacked in several.

    `garch_walk` takes a tuple, and the tests above call it directly, so nothing here
    exercises the module-level loop that builds those tuples or the schedule count that
    reads them back. When `timestamps` became required and the payload grew a fourth
    element, the `_scheduled_blocks` comprehension still unpacked three - which raises
    `ValueError: too many values to unpack` on any non-empty payload list, before a
    single stock is fitted, and no test noticed.

    That is the same shape as the defect it was fixing: a consumer left behind by its
    producer. Checked statically because the loop needs the panel to run at all.

    Both kinds of consumer count: the comprehension that reads `payloads` back, and any
    call site that writes its own tuple - the market-level walk does, outside the pool.
    """
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))

    built = {
        len(arg.elts)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "payloads"
        for arg in node.args
        if isinstance(arg, ast.Tuple)
    }
    assert len(built) == 1, f"payloads are built with differing arity: {sorted(built)}"
    arity = built.pop()

    consumed = {
        (node.iter.lineno, len(node.target.elts))
        for node in ast.walk(tree)
        if isinstance(node, ast.comprehension)
        and isinstance(node.iter, ast.Name)
        and node.iter.id == "payloads"
        and isinstance(node.target, ast.Tuple)
    }
    # 还要检查每个由调用点自行构造、未经上述循环构造的载荷。第 4 节末尾的市场层面滚动计算在 ProcessPoolExecutor 外运行，自行构造元组，因此如果只修改循环，这里仍会报出“可供解包的值不足”。agents-72 发现了这个问题：第一次运行测试夹具时通过了市场状态滚动计算，第二次运行时则在这里失败。
    consumed |= {
        (node.lineno, len(arg.elts))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "garch_walk"
        for arg in node.args
        if isinstance(arg, ast.Tuple)
    }
    wrong = sorted(line for line, size in consumed if size != arity)

    assert not wrong, (
        f"a payload is built or unpacked with the wrong arity at line(s) {wrong}; it "
        f"disagrees with the {arity}-element tuple the loop builds, so this raises "
        "before any fit runs"
    )
