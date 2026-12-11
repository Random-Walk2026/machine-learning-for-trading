# 中文说明
# 按位置读取无序 `group_by` 的结果，就像设了随机种子却什么也没固定住。
#
# 2026-08 的同一天发现的三个缺陷有一个共同点：代码固定了随机性的一个维度，
# 却没有固定顺序。每个案例中，作者都采取了看得见的预防措施——设置种子或排序——
# 正因如此，单靠阅读代码，一个缺陷也没发现。
#
#     hmmlearn GaussianHMM.fit    固定了 random_state；scikit-learn 的 k-means 将计算
#                                 分到多个线程，而浮点加法不满足结合律，因此即便各次运行
#                                 打印出的数字相同，初始均值也会发生变化
#     _bootstrap_median_interval  固定了 seed=42；`rng.choice(values, ...)` 按位置索引，
#                                 因此反转输入顺序就会抽到不同的值，
#                                 F6 图中的区间带也会在每次重新运行时发生变化
#     perturb_clock_and_aggregation  用 `.sort("session")` 固定了按交易时段的排序；数据框来自
#                                 无序的 `group_by`，同一交易时段内 45 条记录的先后顺序
#                                 是任意的，因此无法复现已提交的 `.out` 文件
#
# 这类缺陷比其中任何一个个案都重要。REVIEW.md 的步骤 5a 是这里验证工作的核心：用修复后的代码重新生成自己的证据，如果 `.out` 与同目录脚本的运行结果不符，就判为 REFUTE。**一份无法复现的结果记录，与伪造的记录无从区分**。因此，这种缺陷不仅会产生错误的数值，还会破坏原本用来发现数值错误的机制。它已经造成了实际的工作损失：有一个案例，因为用于测量的脚本本身就没有固定顺序，问题单*和*评审表都错引了该缺陷的影响幅度。
#
# 这三个缺陷都已修复。本次全面排查正是问题单所要求的，其结果不能想当然：问题单明确指出，“是否还有其他缺陷”尚无定论。
#
# ## 这项检查检测什么，又有意略过什么
#
# Polars 不保证 `group_by` 结果的行顺序。对分组结果按位置读取时，有两种不同的取法，各自的顺序由不同环节决定：
#
#     df.group_by(g).agg(...).head(3)   读取的是各组之间的顺序。Polars 没有在任何地方规定
#                                       这个顺序，因此上游代码也不可能将它固定下来。
#                                       单看这条调用链就能作出判断。
#                                       这正是本检查会报告的情况。
#
#     df.group_by(g).tail(1)            在各组内部选取行，因此结果取决于分组前数据框的行顺序，
#                                       而这个顺序往往早已在别处确定。
#                                       `26_mlops_governance/05_feast_feature_store.py:308`
#                                       对 `panel` 分组，排序操作却在相隔三层的函数中。
#                                       仅凭这条调用链就报告问题只能是猜测，
#                                       因此这种情况不在检查范围内。
#
# 把范围限定在第一种情况，才能保证检查报告的问题有据可依，无须靠启发式规则猜测。静态检查如果做不到这一点，人们就会习惯于绕过它。
#
# 只有在分组与读取之间排序才有效：`.head(3).sort(k)` 先任意取出三个组，再把它们排好。设置 `maintain_order=True` 也有效。在两者之间调用 `select`，且其中每个表达式都包含聚合运算，也同样有效，因为结果只剩一行。`agg` 不符合这个条件，因为分组后它会为每组生成一行；单独使用 `select(pl.col('k'))` 则根本不会减少行数。
#
# 这项检查只分析语法，因此既看不到分散在多条语句中的调用链，也看不到通过变量传递的顺序依赖。它只涵盖三种情况中的一种。另外两种是在顺序未确定的数据框上使用 `rng.choice`，以及调用 `.fit()` 时底层库并行执行初始化。这两种情况都无法通过此类检查发现。
"""A positional read of an unordered `group_by` is a seed that fixes nothing.

Three defects found on one day in 2026-08 shared a shape: something pinned one
dimension of randomness and left ordering free, and in every case the author had
taken a visible precaution - a seed, a sort - which is why none was caught by
reading.

    hmmlearn GaussianHMM.fit    random_state pinned; scikit-learn's k-means split
                                its work across threads, and float addition is not
                                associative, so the initial means moved between runs
                                that printed identical numbers
    _bootstrap_median_interval  seed=42 pinned; `rng.choice(values, ...)` indexes
                                POSITIONALLY, so a reversed input drew differently
                                and F6's ribbon changed on every re-run
    perturb_clock_and_aggregation  `.sort("session")` pinned; the frame came from an
                                unordered `group_by` and 45 ties on one session broke
                                arbitrarily, so the committed `.out` did not reproduce

That class matters more than any of its instances. REVIEW.md step 5a - re-run your
own evidence against the fixed code, and a `.out` that disagrees with the script
beside it is a REFUTE - is the backbone of verification here, and **a capture that
cannot reproduce itself is indistinguishable from one that was fabricated**. So this
defect does not merely produce wrong numbers; it consumes the mechanism that would
detect wrong numbers. It has already cost real work: one instance's magnitude was
quoted wrongly in the issue *and* in a review sheet, because the script measuring it
was itself unpinned.

All three are fixed. This is the sweep the issue asked for and could not assume:
"Whether there are more" was explicitly unestablished.

## What this detects, and what it deliberately does not

Polars does not guarantee the row order of a `group_by`. Two things can be read out of
one positionally, and they are decided in different places:

    df.group_by(g).agg(...).head(3)   reads the order of the GROUPS. Polars establishes
                                      that nowhere, so no upstream code can have fixed
                                      it and the chain alone settles the question. This
                                      is what the check reports.

    df.group_by(g).tail(1)            picks WITHIN each group, so it is decided by the
                                      order of the frame that was grouped - which is
                                      routinely established somewhere else entirely.
                                      `26_mlops_governance/05_feast_feature_store.py:308`
                                      groups a `panel` whose sort happens three
                                      functions away. Flagging that from the chain would
                                      be a guess, so this arm is out of scope.

Scoping to the first is what makes the check sound rather than heuristic, and a
soundness a static check does not have is a check people learn to override.

Only a sort BETWEEN the grouping and the read counts: `.head(3).sort(k)` takes three
arbitrary groups and then tidies them. `maintain_order=True` counts. So does a `select`
in between whose EVERY expression contains an aggregate, which leaves one row - an
`agg` does not, because after a grouping it produces one row per group, and a bare
`select(pl.col('k'))` reduces nothing at all.

It is syntactic, so it sees neither a chain split across statements nor an order
dependence arriving through a variable. And it is one arm of three: `rng.choice` over a
frame whose order is not established, and a `.fit()` whose library parallelises its
initialiser, are the others, and neither is visible to a check like this.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
EXCLUDE_PARTS = {".venv", "__pycache__", "archive", "_archive", ".git", "node_modules"}

# 依赖组间顺序的读取操作。对分组结果调用 `head`/`tail`/`first`/`last` 也属于此类：
# 它们取的是前 n 个组，而非每组的前 n 行。
GROUP_ORDER_READS = frozenset(
    {"row", "item", "to_list", "to_numpy", "to_series", "head", "tail", "first", "last"}
)
# 直接对 group_by 调用这四个同名方法，则是在每组内部选取行。
# 这是另一个问题，本检查不作判断。见 `unordered_read`。
PER_GROUP_PICKS = frozenset({"head", "tail", "first", "last"})
ORDERING = frozenset({"sort", "sort_by", "top_k", "bottom_k"})
# 聚合运算：每种运算都将一列归约为一个值。
AGGREGATES = frozenset(
    {
        "median", "mean", "sum", "max", "min", "len", "n_unique", "std", "var",
        "quantile", "first", "last", "count",
    }
)  # fmt: skip
# 这些操作可以与聚合运算一起使用，不会增加行数。单独使用时，它们只是投影，会保留所有行。
# 因此，`select` 的每个表达式都需要包含聚合运算，只在其中某处出现一次并不够。
WRAPPERS = frozenset({"alias", "col", "cast", "round", "fill_null", "fill_nan"})


def _chain(node: ast.AST) -> tuple[list[str], list[ast.Call]]:
    # 中文说明
    # `a.b().c().d()` 的方法名和调用节点，按从内到外的顺序排列。
    """Method names and call nodes of `a.b().c().d()`, innermost first."""
    calls: list[ast.Call] = []
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        calls.append(node)
        node = node.func.value
    calls.reverse()
    return [c.func.attr for c in calls], calls  # type: ignore[union-attr]


def _expression_names(node: ast.AST) -> list[str]:
    return [
        inner.func.attr
        for inner in ast.walk(node)
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
    ]


def _collapses_to_one_row(call: ast.Call) -> bool:
    # 中文说明
    # 判断调用链的这一环是否只留下一行，从而可以安全地按位置读取。
    #
    # 仅适用于 `select`。在 `group_by` 之后调用 `agg` 会为每组生成一行，因此无法从其中的聚合运算判断读取时会有多少行。
    #
    # 每个表达式都必须包含聚合运算，只有一个表达式包含还不够：
    # `select(pl.col('a').median(), pl.col('b'))` 会为 `b` 的每个值保留一行。如果只检查名称是否在允许范围内，普通投影也会通过——
    # `select(pl.col('k'))` 只用了 `col`，根本不会减少行数。
    #
    # 只检查调用的参数。遍历调用节点本身会深入到接收该调用的对象，这样每一环都会继承此前所有调用的名称，
    # 对 `select` 的判断也就会取决于生成其输入的调用链。
    """Whether this link leaves a single row, making a positional read of it safe.

    `select` only. An `agg` after a `group_by` produces one row PER GROUP, so its
    aggregates say nothing about how many rows the read will see.

    EVERY expression must contain an aggregate, not merely one of them:
    `select(pl.col('a').median(), pl.col('b'))` keeps a row per value of `b`. And
    checking only that the names are "allowed" accepts a plain projection -
    `select(pl.col('k'))` is `col` alone, which reduces nothing.

    Only the call's ARGUMENTS are inspected. Walking the node itself descends into its
    receiver, so every link would inherit the names of everything before it and a
    `select` would be judged by the chain that produced its input.
    """
    if call.func.attr != "select":  # type: ignore[union-attr]
        return False
    args = [*call.args, *(k.value for k in call.keywords)]
    if not args:
        return False
    for arg in args:
        # 表达式生成器或表达式列表作为一个参数传入，其中可以包含多个表达式。
        parts = arg.elts if isinstance(arg, ast.List | ast.Tuple) else [arg]
        for part in parts:
            names = _expression_names(part)
            if not names or not any(n in AGGREGATES for n in names):
                return False
            if any(n not in AGGREGATES and n not in WRAPPERS for n in names):
                return False
    return True


def unordered_read(call: ast.Call) -> str | None:
    # 中文说明
    # 返回判定此调用链读取了 `group_by` 未固定的组间顺序的理由，否则返回 None。
    """Why this chain reads the order of a `group_by` that nothing has fixed, or None."""
    names, calls = _chain(call)
    if not names or names[-1] not in GROUP_ORDER_READS or "group_by" not in names[:-1]:
        return None
    group = len(names) - 2 - names[-2::-1].index("group_by")
    read = len(names) - 1
    if any(kw.arg == "maintain_order" for kw in calls[group].keywords):
        return None
    if read == group + 1 and names[read] in PER_GROUP_PICKS:
        # `.group_by(g).tail(1)` 在各组内部选取行，因此结果取决于分组前数据框的行顺序，
        # 而这个顺序通常在调用链之外就已确定。
        # `26_mlops_governance/05_feast_feature_store.py:308` 对 `panel` 分组，
        # 排序却发生在相隔三层的 `load_model_vintage` 函数中。在这里报告问题会造成误报，
        # 而链内也没有证据可以推翻这项报告，因此将这种情况排除在检查范围之外，不作猜测。
        return None
    # 只有在分组与读取之间排序才有效。事后排序只能给已经任意取出的子集排序，
    # 这正是本检查曾经漏掉的情况：
    # `.group_by(k).agg(pl.len()).head(3).sort(k)` 返回的是任意选取后排好序的三个组。
    if any(name in ORDERING for name in names[group + 1 : read]):
        return None
    if any(_collapses_to_one_row(link) for link in calls[group + 1 : read]):
        return None
    return f".{names[read]}() reads the group order, which no sort has fixed"


def _findings(source: str, label: str = "<source>") -> list[str]:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return []
    # 要检查调用链的每一环，不能只看最外层。读取结果在读取发生时就已确定：
    # `.group_by(k).agg(pl.len()).head(3).sort(k)` 先任意取出三个组，再对这个子集排序。
    # 只看最外层的 `.sort` 就会漏掉问题。
    lines = source.splitlines()
    out = []
    for node in ast.walk(module):
        if not isinstance(node, ast.Call):
            continue
        if why := unordered_read(node):
            out.append(f"{label}:{node.lineno}: {why} — {lines[node.lineno - 1].strip()[:80]}")
    return out


def _scanned_files() -> list[Path]:
    trees = ["case_studies", "utils"] + [
        p.name for p in REPO_ROOT.iterdir() if p.is_dir() and re.match(r"^\d\d_", p.name)
    ]
    return [
        py
        for tree in trees
        for py in sorted((REPO_ROOT / tree).rglob("*.py"))
        if EXCLUDE_PARTS.isdisjoint(py.parts)
    ]


# -----------------------------------------------------------------------------
# 每种调用形式都配有一个应当命中和一个不应命中的测试用例，
# 这样，上述排查才有实测依据，而非仅凭断言。
# -----------------------------------------------------------------------------

HITS = [
    ("group order read positionally", "top = df.group_by('k').agg(pl.col('v').sum()).head(3)\n"),
    ("row(0) on many groups", "first = df.group_by('k').agg(pl.col('v').sum()).row(0)\n"),
    ("to_list of an unordered grouping", "ks = df.group_by('k').len().to_list()\n"),
    (
        "sorted only after the arbitrary subset was taken",
        "top = df.group_by('k').agg(pl.len()).head(3).sort('k')\n",
    ),
    (
        "a projection is not a reduction",
        "top = df.group_by('k').agg(pl.len()).select(pl.col('k')).head(3)\n",
    ),
    (
        "one aggregate does not excuse the other expression",
        "v = df.group_by('k').agg(pl.len()).select(pl.col('a').median(), pl.col('b')).row(0)\n",
    ),
]

NO_HITS = [
    ("sorted before grouping", "one = df.sort('v').group_by('k').first()\n"),
    ("maintain_order", "top = df.group_by('k', maintain_order=True).agg(pl.len()).head(3)\n"),
    ("sorted after grouping", "top = df.group_by('k').agg(pl.len()).sort('k').head(3)\n"),
    (
        "collapsed to one row",
        "v = df.group_by('k').agg(pl.col('a').n_unique()).select(pl.col('a').median()).row(0)\n",
    ),
    ("an aggregate expression, not a frame method", "e = pl.col('v').sort_by('t').first()\n"),
    ("a per-group pick, which this check does not judge", "one = df.group_by('k').first()\n"),
    ("a per-group pick then presentation order", "s = df.group_by('k').tail(1).sort('k')\n"),
    (
        "a namespace method that is not a frame read",
        "b = pl.col('s').str.split('_').list.first()\n",
    ),
    ("no grouping at all", "top = df.sort('v').head(3)\n"),
    ("a plain aggregation nobody reads positionally", "g = df.group_by('k').agg(pl.len())\n"),
]


@pytest.mark.parametrize(("label", "source"), HITS, ids=[h[0] for h in HITS])
def test_the_detector_sees_each_unordered_read(label: str, source: str):
    assert _findings(source), f"missed: {label}"


@pytest.mark.parametrize(("label", "source"), NO_HITS, ids=[n[0] for n in NO_HITS])
def test_the_detector_does_not_fire_on_ordered_code(label: str, source: str):
    assert not _findings(source), f"false positive on: {label}"


def test_a_sort_after_the_read_does_not_rescue_it():
    # 中文说明
    # 给任意取出的子集排序，并不能改变其选取的任意性。
    #
    # 只检查调用链最外层的调用就会漏掉这个问题，因为最外层是 `.sort`，看起来已经排过序了。此时那三个组早已选定。
    """Ordering an arbitrary subset leaves it arbitrary.

    Judging only the outermost call of a chain misses this, because the outermost call
    is the `.sort` and it looks like ordering. The three groups were already chosen.
    """
    findings = _findings("top = df.group_by('k').agg(pl.len()).head(3).sort('k')\n")

    assert findings and "group order" in findings[0]


# -----------------------------------------------------------------------------
# 全面排查
# -----------------------------------------------------------------------------


def test_no_positional_read_of_an_unordered_group_by():
    # 中文说明
    # 代码树中没有这类问题，今后也应保持如此。
    #
    # 排查没有发现需要保留的待处理项，因此没有待处理问题的基线清单。首轮文本扫描报告了 97 个候选项，首轮 AST 扫描报告了 39 个；两轮结果中大多是先排序再分组的调用链，这些代码是正确的。最终需要逐一判定的四项也全部正确：要么先对整个数据框排序，再在每组内选取行，要么用 `select` 选取聚合结果，最后只留下一行。上面的测试用例固定的正是让这些情况通过检查的规则。
    """The tree is clean, and stays clean.

    There is no pending baseline because the sweep found nothing to carry. The first
    text-based pass reported 97 candidates and the first AST pass 39; both were
    dominated by chains that sort before grouping, which is correct code. Every one of
    the four that survived to adjudication was also correct - a per-group pick after a
    full sort, or a `select` of aggregates that leaves one row - and the rules that
    forgive them are the ones the fixtures above pin.
    """
    findings = [
        line
        for path in _scanned_files()
        for line in _findings(
            path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT).as_posix()
        )
    ]

    assert not findings, (
        "a positional read of a group_by whose order nothing fixed. Polars does not "
        "guarantee group order, so this is a result that changes between runs on "
        "byte-identical input - and a capture that cannot reproduce itself is "
        "indistinguishable from one that was fabricated. Sort before the read, or pass "
        "maintain_order=True:\n  " + "\n  ".join(findings)
    )


def test_the_sweep_actually_reads_the_corpus():
    # 中文说明
    # 如果扫描没有找到任何文件，也没有给出提示，上面的断言仍会通过。
    """A scan that silently found no files would pass the assertion above."""
    files = _scanned_files()

    assert len(files) > 200, f"only {len(files)} files scanned; the globs are wrong"
    assert any("case_studies" in f.parts for f in files)
