# 中文说明
# sp500_equity_option_analytics 的标的名单由数据集决定，不随单次运行的日期窗口而变。
#
# `config/setup.yaml` 在 `eligibility_rule:
# sp500_with_options` 下声明了 `universe.n_assets: 633`。阶段 02、03 和 04 从期权曲面数据中提取名单，再将股票行情数据限定在名单内，以落实这项声明。有两种可能的错误，两者都曾发生，只是发生在不同时间：
#
# - 完全没有传入名单，导致标签和基于模型的特征产物中混入了五只没有上市期权的股票。
# - 在按请求的日期窗口筛选*之后*才从期权曲面数据中提取名单。这样一来，只要通过 `START_DATE` 缩短窗口，运行时就无法满足声明。文档列出了这个参数，也允许在 `tests/overrides.yaml` 中设置它。使用完整窗口时检查能够通过，因此重跑也没能发现问题，直到审查时才发现。
#
# 标的数量本身**在这里检查，而不在笔记本中检查**。`universe.n_assets` 描述的是生产数据，而 CI 运行流水线所用的精简数据按设计只包含 23 只股票。因此，在笔记本里断言标的数量，会因为数据集规模小而失败，即使数据本身无误。实际情况正是如此，三个笔记本都因此未通过。关于数据集的声明应由针对该数据集的测试来验证。缺少该数据集时，会跳过本文件中的测试。
#
# 不过，把数量检查移出笔记本，并没有让它进入任何实际运行的作业。其中三个测试断言的是生产数据的**绝对**属性：名单中有 633 只股票，而且股票行情数据覆盖的股票比名单更多。`ml4t/third-edition-test-data` 用的也是那份只含 23 只股票的精简数据，因此这些测试在这份数据上失败的原因与笔记本相同。它们带有 `@pytest.mark.production_extract` 标记，CI 会将其排除，只有本地才会用真实数据验证。其余三个测试断言的是对任何一份提取数据都成立的*关系*：名单中的每只股票都有行情数据，缩短窗口后股票数量少于声明值，名单的提取不依赖请求的窗口。这三个测试经参数化后共有六个用例，CI 作业真正能用作通过条件的是这些用例。
"""The sp500_equity_option_analytics roster is a property of the dataset, not of a run's window.

`config/setup.yaml` declares `universe.n_assets: 633` under `eligibility_rule:
sp500_with_options`, and stages 02, 03 and 04 enforce it by deriving the roster from the
option-surface extract and bounding the share bars to it. Two things can go wrong and both
did, at different times:

- Passing no roster at all, which is how the label and model-based artifacts came to carry
  five names with no listed options.
- Deriving the roster from the surface *after* the requested date window, which makes the
  declaration fail on any run that narrows `START_DATE` - a documented parameter that
  `tests/overrides.yaml` is allowed to set. It passes at the full window, which is why it
  survived a re-run and was caught only by review.

The count itself is checked **here and not in the notebooks**. `universe.n_assets` describes the
production extract; the reduced one CI runs the pipeline against carries 23 names by design, so an
assertion on the count inside a notebook fails there for being small rather than for being wrong -
which is exactly what it did, taking three notebooks red. A declaration about the dataset belongs
in a test over the dataset, and this file skips when that dataset is absent.

Moving the count out of the notebooks did not put it anywhere that runs, though. Three of these
tests assert an **absolute** property of the production extract - 633 names, and a share extract
wider than the roster - and `ml4t/third-edition-test-data` is the same reduced 23-name extract, so
they fail there for the same reason the notebooks did. They carry `@pytest.mark.production_extract`
and CI deselects them; they are verified locally against the real data and nowhere else. The other
three assert *relations* that hold on any extract - every roster name has bars, a narrowed window
holds fewer names than the declaration, the roster is not read off the requested window - and those
three, six cases once parametrized, are the ones a CI job can actually gate.
"""

import ast

import polars as pl
import pytest
import yaml

from data import load_sp500_daily_bars, load_sp500_options_surface
from data.exceptions import DataNotFoundError
from utils import CASE_STUDIES_DIR

CASE_STUDY_ID = "sp500_equity_option_analytics"
ROSTER_STAGES = ("02_labels", "03_financial_features", "04_model_based_features")


def _window(start: str, end: str) -> pl.Expr:
    return pl.col("timestamp").is_between(pl.lit(start).str.to_date(), pl.lit(end).str.to_date())


@pytest.fixture(scope="module")
def declared_n_assets() -> int:
    setup = yaml.safe_load((CASE_STUDIES_DIR / CASE_STUDY_ID / "config" / "setup.yaml").read_text())
    return setup["universe"]["n_assets"]


# 模块文档字符串说，缺少数据集时会跳过本文件中的测试，但原先并非如此。数据集缺失时，加载器会抛出 DataNotFoundError，所以下面的 is_empty() 检查根本执行不到，七个测试全都在准备阶段报错。只有在完全没有数据的检出副本中才看得出这一区别。案例研究矩阵之外的每个 CI 作业都是这种情况，但没有任何作业运行过这个文件，因此这项保护措施从未得到检验。
def _or_skip(load, what: str) -> pl.DataFrame:
    try:
        frame = load()
    except DataNotFoundError:
        pytest.skip(f"no {what} in this data checkout")
    if frame.is_empty():
        pytest.skip(f"no {what} in this data checkout")
    return frame


@pytest.fixture(scope="module")
def surface(populated_data_dir):
    return _or_skip(load_sp500_options_surface, "sp500 option surface")


@pytest.fixture(scope="module")
def bars(populated_data_dir):
    return _or_skip(load_sp500_daily_bars, "sp500 daily bars")


@pytest.mark.production_extract
def test_the_unbounded_roster_is_the_declared_universe(surface, declared_n_assets):
    # 中文说明
    # `n_assets` 声明的标的数量与期权曲面数据中的实际数量一致。
    """What `n_assets` claims is what the surface extract holds."""
    roster = set(surface["symbol"].unique().to_list())
    assert len(roster) == declared_n_assets


def test_every_roster_name_has_share_bars(surface, bars):
    # 中文说明
    # 凡是能参与排名的股票，都必须有可供交易的价格。
    """A name that can be ranked must have a price to trade at."""
    roster = set(surface["symbol"].unique().to_list())
    assert not roster - set(bars["symbol"].unique().to_list())


@pytest.mark.production_extract
def test_the_bars_carry_names_the_universe_does_not(surface, bars):
    # 中文说明
    # 原有检查遗漏了反方向的验证。
    #
    # 两项检查都通过仍然不够：股票行情数据的覆盖范围比名单更广，混入产物的正是名单之外的股票。如果这里算出的差集变为空集，说明按名单筛选已不再起作用，整个验证就只靠上面的测试了。
    """The direction the original guard did not check.

    Both guards passing is not enough: the share extract is wider than the roster, and it is
    the surplus that reached the artifacts. If this ever comes back empty the bound has
    stopped doing anything and the test above is carrying the whole check.
    """
    roster = set(surface["symbol"].unique().to_list())
    surplus = set(bars["symbol"].unique().to_list()) - roster
    assert surplus, "the share extract no longer carries a name outside the roster"
    assert not any(sym in roster for sym in surplus)


@pytest.mark.parametrize(
    ("start", "end"), [("2020-01-01", "2020-12-31"), ("2021-06-01", "2021-12-31")]
)
def test_a_narrowed_window_holds_fewer_names_than_the_declaration(
    surface, declared_n_assets, start, end
):
    # 中文说明
    # 为什么不能从请求的窗口中提取名单。
    #
    # 数据直接展示了这个缺陷，无须另作论证：在较短的窗口内，期权曲面数据中的股票数量严格小于 `n_assets`。因此，如果笔记本在应用 `START_DATE` 之后才提取名单，断言所要求的数量就不可能达到。
    """Why the roster may not be read off the requested window.

    This is the defect itself, stated as data rather than as an argument: inside a shorter
    window the surface carries strictly fewer names than `n_assets`, so a notebook deriving
    its roster after applying `START_DATE` asserts against a number that cannot hold.
    """
    windowed = surface.filter(_window(start, end))["symbol"].n_unique()
    assert 0 < windowed < declared_n_assets


@pytest.mark.production_extract
@pytest.mark.parametrize(
    ("start", "end"), [("2020-01-01", "2020-12-31"), ("2017-01-01", "2021-12-31")]
)
def test_the_roster_bounds_a_narrowed_panel_without_shrinking_itself(
    surface, bars, declared_n_assets, start, end
):
    # 中文说明
    # 阶段 02、03 和 04 采用同一种做法：从完整数据中提取名单，按日期窗口构建面板。
    """The shape stages 02, 03 and 04 use: roster off the whole extract, panel off the window."""
    roster = sorted(surface["symbol"].unique().to_list())
    assert len(roster) == declared_n_assets

    panel = bars.filter(_window(start, end) & pl.col("symbol").is_in(roster))
    assert not panel.is_empty()
    assert set(panel["symbol"].unique().to_list()) <= set(roster)
    assert panel["timestamp"].min() >= pl.Series([start]).str.to_date()[0]
    assert panel["timestamp"].max() <= pl.Series([end]).str.to_date()[0]


def _roster_source_call(stem: str) -> ast.Call:
    # 中文说明
    # 找到为笔记本中的 ROSTER 提供数据的 `load_sp500_options_surface(...)` 调用。
    #
    # 从赋值语句开始沿语法树追溯调用，无须匹配文本，因此重新排版代码单元不会影响检查结果。
    """The `load_sp500_options_surface(...)` call whose result the notebook's ROSTER reads.

    Found by walking from the assignment rather than by matching text, so reformatting the
    cell cannot make the check pass or fail.
    """
    tree = ast.parse((CASE_STUDIES_DIR / CASE_STUDY_ID / f"{stem}.py").read_text())
    names: dict[str, ast.expr] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = node.value

    assert "ROSTER" in names, f"{stem} has no ROSTER assignment"
    seen: set[str] = set()
    frontier = [names["ROSTER"]]
    while frontier:
        node = frontier.pop()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                func = sub.func
                if isinstance(func, ast.Name) and func.id == "load_sp500_options_surface":
                    return sub
            if isinstance(sub, ast.Name) and sub.id in names and sub.id not in seen:
                seen.add(sub.id)
                frontier.append(names[sub.id])
    raise AssertionError(f"{stem}'s ROSTER does not come from load_sp500_options_surface")


@pytest.mark.parametrize("stem", ROSTER_STAGES)
def test_the_roster_is_not_read_off_the_requested_window(stem):
    # 中文说明
    # 针对上述测试仅加以描述的缺陷，检查它是否再次出现。
    #
    # 上面的测试验证的都是数据本身的性质。即使笔记本重新改为从按日期筛选后的数据框中提取名单，它们也仍会通过。本测试读取笔记本代码：为 `ROSTER` 提供数据的调用不得传入任何日期参数，因为按窗口缩减的名单无法满足 `universe.n_assets` 的要求，任何设置了 `START_DATE` 的运行都会使旁边的断言失败。
    """The regression guard for the defect the tests above only describe.

    Everything above is a statement about the extract and would keep passing if a notebook
    went back to deriving its roster from a date-filtered frame. This reads the notebook: the
    call feeding `ROSTER` must take no date arguments, because a roster narrowed to the
    window cannot satisfy `universe.n_assets` and the assertion beside it would fail on any
    run that sets `START_DATE`.
    """
    call = _roster_source_call(stem)
    passed = {kw.arg for kw in call.keywords} | ({"<positional>"} if call.args else set())
    assert not passed, f"{stem} derives ROSTER from a surface load bounded by {sorted(passed)}"
