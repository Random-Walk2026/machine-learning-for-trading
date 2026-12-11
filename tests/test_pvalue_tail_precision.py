# 中文说明
# 即使检验统计量取极端值，尾部 p 值也必须是有限正数。
#
# 若将双尾 p 值写成 ``2 * (1 - dist.cdf(abs(stat)))``，一旦 ``abs(stat)`` 超过约 8.35，结果就恰好是 ``0.0``。这是因为，早在尾部概率下溢之前，``cdf`` 就已舍入为 ``1.0``，相减会抵消所有剩余的有效数字。在 8.3 处，误差就已达到 60%。生存函数 ``dist.sf`` 直接计算尾部概率，即使概率小到双精度浮点数所能表示的最小正规正数，结果仍然准确::
#
#     |t| = 6.00   2 * (1 - cdf) = 2.138e-09   2 * sf = 2.138e-09
#     |t| = 8.30   2 * (1 - cdf) = 2.220e-16   2 * sf = 1.385e-16
#     |t| = 8.94   2 * (1 - cdf) = 0           2 * sf = 5.702e-19
#
# 讲解统计推断的笔记本不能把计算并未得出的零值打印为 ``p=0``，也不能把 ``p_value_hac`` 存成 ``0.0``。
#
# 两部分测试都在始终运行的 ``test-unit`` 作业中执行，该作业会为数值测试安装 scipy、statsmodels 和 scikit-learn。调用 ``importorskip`` 是为了让只有标准库的环境也能运行静态扫描。CI 的正常流程不会跳过测试，如果在那里跳过了测试，就说明建模所需的软件包缺失。
"""Tail p-values must stay positive and finite for extreme test statistics.

A two-tailed p-value written as ``2 * (1 - dist.cdf(abs(stat)))`` returns exactly
``0.0`` once ``abs(stat)`` passes roughly 8.35, because ``cdf`` rounds to ``1.0``
long before the tail mass underflows: the subtraction cancels every remaining
significant digit. It is already wrong by 60% at 8.3. The survival function
``dist.sf`` evaluates the tail directly and stays accurate to the smallest normal
double::

    |t| = 6.00   2 * (1 - cdf) = 2.138e-09   2 * sf = 2.138e-09
    |t| = 8.30   2 * (1 - cdf) = 2.220e-16   2 * sf = 1.385e-16
    |t| = 8.94   2 * (1 - cdf) = 0           2 * sf = 5.702e-19

A notebook that teaches inference must not print ``p=0`` for a value no
computation produced, and ``p_value_hac`` must not be stored as ``0.0``.

Both halves run in the always-on ``test-unit`` job, which installs scipy,
statsmodels and scikit-learn for the numeric case. The ``importorskip`` calls
keep the static scan usable from a stdlib-only environment; they are not the CI
path, and a skip there would mean the modelling stack went missing.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent

# 扫描各章笔记本、案例研究和共享辅助代码。排除测试文件，因为下面的基准断言刻意使用了有缺陷的写法。
SCANNED_GLOBS = ("[0-9][0-9]_*/*.py", "case_studies/**/*.py", "utils/**/*.py")

# 目前没有待修复的问题，下面的两个断言确保这一状态得以保持。
#
# 原先有 11 处问题，分布在 8 个以两种格式配对保存的教学笔记本中。之所以推迟修复，是因为修改 `.py` 会使已提交的 `.ipynb` 过时，随后来源一致性检查（`.github/scripts/notebook_provenance.py`）会要求重新执行生产流程。
# 第 16 章和第 17 章已在各自的审查中修复了五处，本次改动修复第 7、9 和 15 章中剩余的六处。
#
# 这些暂缓的问题可以在本环境中解决，无须交给别人：那四个笔记本中有三个已经标记为 `executor: local-uv`，因此当前环境正是指定的执行环境。四个笔记本均已修复，从仓库根目录不带参数重新执行，并重新加上了执行标记。
#
# 只有在同一次改动中无法修复某个缺陷时，才可在此重新添加条目记录它，并且必须注明原因。字典为空且上限为零，意味着 SCANNED_GLOBS 范围内任何地方一旦新出现这种写法，测试就会立即失败。
PENDING: dict[str, int] = {}

# 这是待修复问题总数的上限。有了这个上限，测试才能强制执行“只减不增”的规则，而不只是把它写在注释里。
#
# 若无此上限，只要调高已有条目的计数，就能把对应文件中新出现的问题也算进去：`test_no_new_...` 读取的正是这个计数，因此允许缺陷通过的修改本身也掩盖了缺陷。只有总数上限能揭示这种放行，因为调高任一条目的计数却不调低另一条，就会使这里的测试失败。
#
# 每次合入修复时都要降低上限。绝不能提高上限。
PENDING_CEILING = 0


def _is_cdf_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "cdf"
    )


def _is_literal_one(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == 1


def _cdf_bound_names(tree: ast.AST) -> set[str]:
    # 中文说明
    # 所有被赋予某个表达式结果的变量名，其中表达式内部任意位置调用了 ``.cdf``。
    """Names assigned an expression that calls ``.cdf`` anywhere inside it."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            value, targets = node.value, node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value, targets = node.value, [node.target]
        else:
            continue
        if any(_is_cdf_call(n) for n in ast.walk(value)):
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _hits(path: Path, rel: str) -> list[str]:
    # 中文说明
    # 找出单个文件中会引起相消的两种写法。
    #
    # 这里解析语法而不做文本搜索，有两个原因。注释和文档字符串中的文字对 ``ast`` 的这项检查不可见，因此，即使文字提到了这种写法，也不会触发检查；解释附近某行为什么使用 ``sf`` 的注释也一样。此外，跨多行的赋值仍是一个节点，所以即便 ``probability = float(`` 之后的 ``norm.cdf(...)`` 写在下一行，也仍能识别出该变量绑定了 CDF 值。
    #
    # 已知局限：如果通过下标或属性而非直接通过变量名来访问 CDF 值（如 ``1 - result["psr"]``），就无法追踪。
    """Both spellings of the cancellation, in one file.

    Parsed rather than grepped, for two reasons. Comments and docstrings are
    invisible to ``ast``, so prose naming the pattern - including a comment
    explaining why a nearby line uses ``sf`` - does not trip it. And an
    assignment spread over several lines is one node, so
    ``probability = float(`` with the ``norm.cdf(...)`` on the next line is
    still a CDF binding.

    Known limit: a CDF value reached through a subscript or attribute rather
    than a bare name (``1 - result["psr"]``) is not tracked.
    """
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    bound = _cdf_bound_names(tree)
    lines = source.splitlines()

    hits = {
        node.lineno: f"{rel}:{node.lineno}: {lines[node.lineno - 1].strip()}"
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and _is_literal_one(node.left)
        and (
            _is_cdf_call(node.right)
            or (isinstance(node.right, ast.Name) and node.right.id in bound)
        )
    }
    return [hits[line] for line in sorted(hits)]


def _occurrences() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for glob in SCANNED_GLOBS:
        for path in sorted(REPO_ROOT.glob(glob)):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if hits := _hits(path, rel):
                found[rel] = hits
    return found


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("inline", "p = 2 * (1 - stats.t.cdf(abs(t), df=n))\n"),
        ("bound name", "probability = norm.cdf(z)\np_value = 1 - probability\n"),
        (
            "binding wrapped over lines",
            "probability = float(\n    stats.norm.cdf(z_score)\n)\np_value = float(1.0 - probability)\n",
        ),
        (
            "subtraction wrapped over lines",
            "probability = stats.norm.cdf(z)\np_value = (\n    1\n    - probability\n)\n",
        ),
    ],
)
def test_detector_finds_every_layout(tmp_path: Path, label: str, source: str):
    # 中文说明
    # 覆盖所有写法，包括正则表达式识别不出的写法。
    """Every way of writing it, including the ones no regex sees."""
    path = tmp_path / "sample.py"
    path.write_text(source)

    assert _hits(path, "sample.py"), f"missed the {label} layout"


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("sf", "p_value = 2 * stats.t.sf(abs(t), df=n)\n"),
        (
            "a comment naming the pattern",
            "# sf, not 1 - norm.cdf(z), which cancels\np = norm.sf(z)\n",
        ),
        ("a CDF used as a probability", "psr = float(norm.cdf(z))\nis_significant = psr >= 0.95\n"),
        ("an unrelated subtraction", "share = 1 - weight\n"),
    ],
)
def test_detector_does_not_fire_on_correct_code(tmp_path: Path, label: str, source: str):
    path = tmp_path / "sample.py"
    path.write_text(source)

    assert not _hits(path, "sample.py"), f"false positive on {label}"


def test_no_new_tail_probability_is_written_as_one_minus_cdf():
    # 中文说明
    # 静态检查：当前没有相消问题的文件中不得出现这种写法。
    """Static guard: the cancellation cannot appear in a file that is clean today."""
    violations = [
        hit for rel, hits in _occurrences().items() for hit in hits[PENDING.get(rel, 0) :]
    ]

    assert not violations, "use dist.sf(x), not 1 - dist.cdf(x):\n" + "\n".join(violations)


def test_the_backlog_never_grows():
    # 中文说明
    # 调高一个条目的计数，必须用另一个条目的计数下降来抵消；若总数下降，上限也要随之降低。
    #
    # `test_no_new_...` 按文件读取 PENDING，因此只要调高对应条目的计数，新出现的问题就能通过该测试。这里的断言能发现这种情况。
    """A raised row must be paid for by a lowered one, or the ceiling comes down.

    `test_no_new_...` reads PENDING per file, so raising a row is enough to make a
    new occurrence pass it. This is the assertion that notices.
    """
    total = sum(PENDING.values())

    assert total <= PENDING_CEILING, (
        f"the `1 - cdf` backlog grew to {total} against a ceiling of {PENDING_CEILING}. "
        "A row goes up only when another goes down; a genuinely new occurrence is fixed, "
        "never admitted."
    )
    assert total == PENDING_CEILING, (
        f"the backlog is down to {total}: lower PENDING_CEILING to match, so the ground "
        "regained cannot be given back"
    )


def test_pending_baseline_has_no_stale_rows():
    # 中文说明
    # 条目的计数与实际情况不再相符时，必须删除该条目，使基线只减不增。
    """A row that no longer matches must be deleted, so the baseline only shrinks."""
    found = _occurrences()
    stale = [
        f"{rel}: baseline expects {count}, found {len(found.get(rel, []))}"
        for rel, count in PENDING.items()
        if len(found.get(rel, [])) != count
    ]

    assert not stale, "PENDING is out of date - fix the file and drop the row:\n" + "\n".join(stale)


def test_scipy_baseline_confirms_the_cancellation():
    # 中文说明
    # 测试前提：在这里，`1 - cdf` 恰好为零，而 `sf` 仍非零。
    """The premise: `1 - cdf` is exactly zero where `sf` is not."""
    stats = pytest.importorskip("scipy.stats")

    assert 2 * (1 - stats.t.cdf(8.94, df=4231)) == 0.0
    assert 2 * stats.t.sf(8.94, df=4231) > 0.0


def test_dml_hac_pvalue_survives_extreme_t():
    # 中文说明
    # `manual_dml_timeseries` 将 `p_value_hac` 写入登记表。
    #
    # 这里估计处理效应时几乎没有噪声，因此 HAC t 统计量约为 20，已超过 `1 - cdf` 因相消而归零的临界值，但距离真实尾部概率下溢还很远。
    """`manual_dml_timeseries` writes `p_value_hac` into the registry.

    The treatment effect here is estimated almost without noise, so the HAC
    t-statistic lands around 20 - past the point where `1 - cdf` cancels, well
    short of where the true tail mass underflows.
    """
    np = pytest.importorskip("numpy")
    pytest.importorskip("statsmodels")
    pytest.importorskip("sklearn")
    from case_studies.utils.causal import manual_dml_timeseries

    rng = np.random.default_rng(7)
    n = 600
    x = rng.normal(size=(n, 2))
    t = x[:, 0] * 0.5 + rng.normal(scale=0.5, size=n)
    y = x[:, 1] * 0.3 + 0.12 * t + rng.normal(scale=1e-4, size=n)

    result = manual_dml_timeseries(y, t, x, n_folds=5, embargo=5)

    assert abs(result["t_stat_hac"]) > 8.35, "fixture must reach the underflow zone"
    assert result["p_value_hac"] > 0.0, "p-value underflowed to exactly zero"
    assert np.isfinite(result["p_value_hac"])
