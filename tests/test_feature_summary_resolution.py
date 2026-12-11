# 中文说明
# 跨案例研究汇总特征时，不能把缺少产物链接的检出副本误判为空。
#
# 对于任何一个案例研究，只要 `case_study_feature_summary` 无法打开其
# `financial.parquet`，就会报告“无特征”。工作树通过链接从产物库接入各案例的 `features/`
# 目录，因此检出副本缺少这种链接时，会得出一个看似正常、可信却错误的结果：
# 9 个案例研究中只有 7 个有特征，特征数量的范围也仅根据
# 碰巧可见的这七个案例计算。
"""The cross-case-study feature inventory must not read an unwired checkout as an empty one.

`case_study_feature_summary` reported "No features" for any case study whose
`financial.parquet` it could not open. A worktree links each case study's `features/`
directory in from the artifact store, so a checkout missing that link produced a clean,
plausible, wrong answer: 7 of 9 case studies, and a feature-count range taken over the
seven it happened to see.
"""

import ast
import os
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parents[1] / "08_financial_features" / "case_study_feature_summary.py"


def _load_resolver(case_studies_root: Path):
    # 中文说明
    # 从笔记本中提取 ``resolve_feature_panel``，无需执行笔记本。
    """Lift ``resolve_feature_panel`` out of the notebook without executing the notebook."""
    tree = ast.parse(NOTEBOOK.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_feature_panel"
    )
    namespace: dict = {"get_case_study_dir": lambda cs: case_studies_root / cs}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace["resolve_feature_panel"]


@pytest.fixture
def resolve(tmp_path):
    return _load_resolver(tmp_path)


def _case_study(root: Path, name: str, *, features: bool, panel: bool) -> Path:
    case_dir = root / name
    case_dir.mkdir()
    if features:
        (case_dir / "features").mkdir()
        if panel:
            (case_dir / "features" / "financial.parquet").write_bytes(b"PAR1")
    return case_dir


def test_a_panel_on_disk_is_readable(resolve, tmp_path):
    _case_study(tmp_path, "etfs", features=True, panel=True)
    state, path = resolve("etfs")
    assert state == "readable"
    assert path == tmp_path / "etfs" / "features" / "financial.parquet"


def test_a_case_study_with_an_empty_features_dir_is_awaiting(resolve, tmp_path):
    _case_study(tmp_path, "etfs", features=True, panel=False)
    assert resolve("etfs")[0] == "awaiting"


def test_a_case_study_this_checkout_does_not_link_is_unreachable(resolve, tmp_path):
    # 中文说明
    # 缺陷就在这里：笔记本以前会将这种状态报告为“无特征”。
    """The defect: this is the state the notebook used to report as "No features"."""
    _case_study(tmp_path, "etfs", features=False, panel=False)
    assert resolve("etfs")[0] == "unreachable"


def test_the_two_absences_are_distinguishable(resolve, tmp_path):
    # 中文说明
    # `awaiting` 和 `unreachable` 表示两种不同的状态，过去返回的 `None` 将二者混为一谈。
    """`awaiting` and `unreachable` are the two readings the old `None` collapsed."""
    _case_study(tmp_path, "etfs", features=True, panel=False)
    _case_study(tmp_path, "us_equities_panel", features=False, panel=False)
    assert resolve("etfs")[0] != resolve("us_equities_panel")[0]


def _load_refusal(display_names: dict[str, str]):
    # 中文说明
    # 从笔记本中提取 ``refuse_a_partial_view``，无需执行笔记本。
    """Lift ``refuse_a_partial_view`` out of the notebook without executing the notebook."""
    tree = ast.parse(NOTEBOOK.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "refuse_a_partial_view"
    )
    namespace: dict = {
        "os": os,
        "DISPLAY_NAMES": display_names,
        "display_path": str,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace["refuse_a_partial_view"]


@pytest.fixture
def refuse(monkeypatch):
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    return _load_refusal({"etfs": "ETFs", "us_equities_panel": "US Equities"})


def test_the_canonical_store_refuses_a_case_study_it_cannot_see(refuse, tmp_path):
    # 中文说明
    # 已提交的渲染结果在 9 个案例中只涵盖了 7 个，这项检查正是为了阻止这样的运行。
    """The committed 7-of-9 render is the run this refusal exists to stop."""
    with pytest.raises(RuntimeError) as excinfo:
        refuse(
            [("us_equities_panel", tmp_path / "us_equities_panel" / "features" / "f.parquet")], 9
        )
    message = str(excinfo.value)
    assert "1 of 9" in message
    assert "US Equities" in message


def test_every_unreachable_case_study_is_named(refuse, tmp_path):
    with pytest.raises(RuntimeError) as excinfo:
        refuse(
            [
                ("etfs", tmp_path / "etfs" / "features" / "f.parquet"),
                ("us_equities_panel", tmp_path / "us_equities_panel" / "features" / "f.parquet"),
            ],
            9,
        )
    message = str(excinfo.value)
    assert "ETFs" in message and "US Equities" in message


def test_a_fully_visible_checkout_does_not_refuse(refuse):
    refuse([], 9)


def test_a_redirected_output_root_reports_instead_of_refusing(monkeypatch, tmp_path):
    # 中文说明
    # pytest 将每个案例研究都指向一个临时根目录，该目录按设计就是空的。
    """pytest points every case study at a scratch root that holds nothing by design."""
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    refuse_under_redirect = _load_refusal({"etfs": "ETFs"})
    refuse_under_redirect([("etfs", tmp_path / "etfs" / "features" / "f.parquet")], 9)
