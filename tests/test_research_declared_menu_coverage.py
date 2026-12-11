# 中文说明
# 已声明菜单的覆盖检查，只有这一层看得见未被请求的模型。
#
# 各执行笔记本能检查自身是否请求了完整配置范围，却无法看见任何笔记本都未请求的成员。因此在模型族重新汇合的模型分析阶段执行此检查，将 `(family, label, config_name)` 与发布的 YAML 菜单对照。
#
# 逻辑放在 `case_studies.research`，因为所有案例均需要，预防的错误也相同。
"""The declared-menu coverage guard, which is the only check that sees an unrequested model.

Each execution notebook checks that it requested its own complete surface, so none
of them can see a family member that no notebook requests at all. This guard runs
where the families reassemble - model analysis - and compares
`(family, label, config_name)` against the published YAML menus.

It lives in `case_studies.research` rather than in a per-case-study module because
every case study needs it and the failure it prevents is identical in each.
"""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest

from case_studies.research import configured_model_menu, require_declared_menu_coverage
from utils.paths import REPO_ROOT

# 以 REPO_ROOT 为定位基准。若 glob 相对于工作目录，在其他目录运行 pytest 时便搜不到文件，六个参数化测试会在未作断言的情况下通过，相当于本模块所防问题的上一级变体。
CASE_STUDIES = sorted(p.parts[-3] for p in (REPO_ROOT / "case_studies").glob("*/config/setup.yaml"))
IDENTITY = ["family", "label", "config_name"]


@pytest.fixture(autouse=True)
def _read_the_committed_menus(monkeypatch):
    # 中文说明
    # `load_configs` 会遵从 ML4T_OUTPUT_DIR；这些测试需要的是提交进仓库的菜单。
    """`load_configs` honours ML4T_OUTPUT_DIR; these tests want the committed menus."""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)


def test_every_case_study_has_a_readable_menu():
    # 中文说明
    # 任何位置出现读者无法解析的配置，都是缺陷。
    """A config the reader cannot resolve is a defect wherever it is."""
    assert CASE_STUDIES, "no case studies discovered"
    for case_study in CASE_STUDIES:
        menu = configured_model_menu(case_study)
        assert menu.height > 0, case_study
        assert set(menu.columns) == set(IDENTITY), case_study
        assert menu.height == menu.unique().height, f"{case_study} declares a duplicate member"


def test_a_menu_that_declares_a_model_twice_is_refused(tmp_path, monkeypatch):
    # 中文说明
    # 上面的检查自身无法捕捉重复项，必须在读取处检查。
    """The check above cannot fail on its own - the duplicate has to be caught where it is read."""
    from case_studies.research import model_planning
    from utils import artifact_specs, modeling

    # `configured_model_menu` 在函数体内部导入这些对象，因此测试替身应装在它所导入的模块上，而非 model_planning 自身。
    monkeypatch.setattr(
        model_planning, "registered_adapters", lambda kind: [SimpleNamespace(name="linear")]
    )
    monkeypatch.setattr(
        artifact_specs, "load_setup_config", lambda case_study: {"labels": {"primary": "fwd_ret"}}
    )
    monkeypatch.setattr(model_planning, "get_case_study_dir", lambda case_study: tmp_path)
    menu_dir = tmp_path / "config" / "training"
    menu_dir.mkdir(parents=True)
    (menu_dir / "fwd_ret.yaml").write_text("linear:\n  - ols\n  - ols\n")
    monkeypatch.setattr(
        modeling,
        "load_configs",
        lambda case_study, label, family: [{"config_name": "ols"}, {"config_name": "ols"}],
    )

    with pytest.raises(ValueError, match="declare a model more than once"):
        configured_model_menu("example")


def test_causal_dml_is_excluded_by_the_adapter_rule_not_a_list():
    # 中文说明
    # `causal_dml` 位于同一 YAML 中，但不属于预测型模型族。
    """`causal_dml` sits in the same YAML and is not a predictive family."""
    for case_study in CASE_STUDIES:
        families = set(configured_model_menu(case_study).get_column("family"))
        assert "causal_dml" not in families, case_study
        assert families, case_study


def test_an_unknown_label_is_refused():
    with pytest.raises(ValueError, match="unknown labels"):
        configured_model_menu(CASE_STUDIES[0], labels=["fwd_ret_nonesuch"])


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_the_complete_menu_passes_its_own_coverage_check(case_study):
    declared = configured_model_menu(case_study)
    assert require_declared_menu_coverage(declared, case_study=case_study).is_empty()


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_a_missing_member_fails_closed_and_names_itself(case_study):
    declared = configured_model_menu(case_study)
    dropped = declared.row(0, named=True)
    short = declared.filter(
        ~(
            (pl.col("family") == dropped["family"])
            & (pl.col("label") == dropped["label"])
            & (pl.col("config_name") == dropped["config_name"])
        )
    )
    with pytest.raises(RuntimeError, match="omits declared models") as excinfo:
        require_declared_menu_coverage(short, case_study=case_study)
    # 计数无法检出这一问题，因此消息必须给出成员名称。
    assert dropped["config_name"] in str(excinfo.value)
    assert case_study in str(excinfo.value)


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_the_right_height_on_the_wrong_labels_still_fails(case_study):
    # 中文说明
    # 这解释了为何覆盖率检查应比较标识。
    #
    # 在单个标签上构造行数与全菜单相等的计划，正是已知的漏检方式。仅恢复行数不能改变判定。
    """Why coverage compares identity and not a row count.

    A plan of full menu length built on one label is the documented way this slips
    through, so restoring the height must not restore the verdict.
    """
    declared = configured_model_menu(case_study)
    labels = declared.get_column("label").unique().sort().to_list()
    if len(labels) < 2:
        pytest.skip(f"{case_study} declares one label; the swap needs two")
    dropped = declared.filter(pl.col("label") != labels[0])
    missing = declared.height - dropped.height
    # 加入菜单确实声明过的行，将总行数恢复到完全一致。这些行会被检查器自己的 unique() 合并，说明可以伪造行数，却不能这样恢复缺失的标识。
    padding = declared.filter(pl.col("label") == labels[1]).head(1)
    padded = pl.concat([dropped, *([padding] * missing)])
    assert padded.height == declared.height
    with pytest.raises(RuntimeError, match="omits declared models"):
        require_declared_menu_coverage(padded, case_study=case_study)


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_a_member_no_menu_declares_fails_closed(case_study):
    declared = configured_model_menu(case_study)
    invented = pl.DataFrame(
        {
            "family": ["linear"],
            "label": [declared.get_column("label")[0]],
            "config_name": ["ridge_a_invented"],
        },
        schema={"family": pl.String, "label": pl.String, "config_name": pl.String},
    )
    with pytest.raises(RuntimeError, match="no menu declares"):
        require_declared_menu_coverage(pl.concat([declared, invented]), case_study=case_study)


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_a_stale_exclusion_fails_closed(case_study):
    # 中文说明
    # 排除项在其对应缺口补齐后仍然存在，会遮蔽下一个缺口。
    """An exclusion outliving its gap hides the next one."""
    declared = configured_model_menu(case_study)
    with pytest.raises(ValueError, match="match no configured model"):
        require_declared_menu_coverage(
            declared, case_study=case_study, unfitted={("gbm", "leaves_no_such"): "gone"}
        )


def test_an_excluded_member_is_returned_with_its_reason_and_is_load_bearing():
    # 中文说明
    # sp500_equity_option_analytics 声明了 `nlinear`，但没有笔记本拟合它。
    """sp500_equity_option_analytics declares `nlinear` and no notebook fits it."""
    case_study = "sp500_equity_option_analytics"
    declared = configured_model_menu(case_study)
    without = declared.filter(
        ~((pl.col("family") == "deep_learning") & (pl.col("config_name") == "nlinear"))
    )
    unfitted = {("deep_learning", "nlinear"): "no notebook fits it"}
    excluded = require_declared_menu_coverage(without, case_study=case_study, unfitted=unfitted)
    assert set(excluded.get_column("config_name")) == {"nlinear"}
    assert excluded.height == 3
    assert excluded.get_column("reason").is_not_null().all()
    # 移除排除项后，相同候选集合必须无法通过，证明该项在发挥作用。
    with pytest.raises(RuntimeError, match="omits declared models"):
        require_declared_menu_coverage(without, case_study=case_study)


def test_a_population_missing_the_identity_columns_is_refused():
    case_study = CASE_STUDIES[0]
    declared = configured_model_menu(case_study).drop("config_name")
    with pytest.raises(ValueError, match="missing"):
        require_declared_menu_coverage(declared, case_study=case_study)
