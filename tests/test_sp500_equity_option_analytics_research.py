# 中文说明
# 本案例研究的工作流模块有哪些行为未被共享测试覆盖。
#
# `model_request_catalog` 和 `require_complete_canonical_requests` 属于本模块，
# 只有这里会测试它们的**拒绝**路径。笔记本运行时一旦触发
# 检查，就会运行失败，而笔记本测试流程只会走
# 通过分支。`tests/overrides.yaml` 没有缩减 `11a_pca`、
# `11c_conditional_autoencoder`、`11d_stochastic_discount_factor` 和
# `11e_supervised_autoencoder` 的执行规模，因此它们的执行层级确实会解析为
# `ExecutionTier.CANONICAL`，也确实会走到通过分支。
#
# 对已声明菜单的覆盖检查已移至 `case_studies.research`，
# `tests/test_research_declared_menu_coverage.py` 针对全部九个案例研究测试这项检查。
# 这里仅保留一个测试，验证轻量封装函数能否正确调用共享检查，
# 因为这一侧现在只有调用关系可能出错。
#
# `load_configs` 通过 `get_case_study_dir` 查找训练菜单，后者
# 遵循 `ML4T_OUTPUT_DIR` 的设置。CI 在整个工作流中设置该变量，但只有会话级
# `seeded_output_dir` 测试夹具会向对应目录写入内容。这些测试需要仓库中已提交的
# 菜单，而非精简副本，因此下面的夹具会清除重定向，避免结果依赖于
# 先前的模块是否碰巧初始化过该目录。
"""What this case study's own workflow module covers that the shared tests do not.

`model_request_catalog` and `require_complete_canonical_requests` are this module's,
and their **refusal** paths are reached nowhere else - a notebook run cannot make a
guard fire without failing the run, and the notebook lane only ever exercises the
passing side. `tests/overrides.yaml` leaves `11a_pca`,
`11c_conditional_autoencoder`, `11d_stochastic_discount_factor` and
`11e_supervised_autoencoder` without a reduction, so those do resolve
`ExecutionTier.CANONICAL` and do reach the passing branch.

The declared-menu guard itself moved to `case_studies.research` and is tested
against all nine case studies in `tests/test_research_declared_menu_coverage.py`.
What remains here is one test that the thin wrappers route to it correctly, since
wiring is the only thing that can now break on this side.

`load_configs` resolves the training menus through `get_case_study_dir`, which
honours `ML4T_OUTPUT_DIR`; CI sets that workflow-wide and only the session-scoped
`seeded_output_dir` fixture populates it. These tests want the repo's committed
menus, not a trimmed copy, so the fixture below clears the redirect rather than
depending on whether an earlier module happened to seed it.
"""

from __future__ import annotations

import polars as pl
import pytest

from case_studies.sp500_equity_option_analytics.research_workflow import (
    configured_model_menu,
    model_request_catalog,
    published_labels,
    require_complete_canonical_requests,
    require_declared_menu_coverage,
)

CASE_STUDY_NAME = "sp500_equity_option_analytics"
PRIMARY = "fwd_ret_5d"
UNFITTED = {("deep_learning", "nlinear"): "no notebook fits it"}


@pytest.fixture(autouse=True)
def _read_the_committed_menus(monkeypatch):
    # 中文说明
    # 读取 `case_studies/`，而非其他模块预先写入 `ML4T_OUTPUT_DIR` 的副本。
    """Read `case_studies/`, not an `ML4T_OUTPUT_DIR` copy some other module seeded."""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)


def _covered() -> pl.DataFrame:
    # 中文说明
    # 从已声明的菜单中剔除所有笔记本都未拟合的模型配置。
    """The declared menu minus the members no notebook fits."""
    excluded = pl.DataFrame(
        {"family": ["deep_learning"], "config_name": ["nlinear"]},
        schema={"family": pl.String, "config_name": pl.String},
    )
    return configured_model_menu().join(excluded, on=["family", "config_name"], how="anti")


def test_the_published_labels_lead_with_the_primary():
    labels = published_labels()
    assert labels[0] == PRIMARY
    assert len(set(labels)) == len(labels)


def test_the_menu_covers_every_label_that_declares_a_family():
    menu = configured_model_menu()
    assert set(menu.columns) == {"family", "config_name", "label"}
    assert menu.height == menu.unique().height
    # `causal_dml` 也在同一份 YAML 中声明，但不属于预测模型族，
    # 因此必须由适配器规则将其排除，不能靠逐项列举。
    assert "causal_dml" not in set(menu.get_column("family"))
    assert {"linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"} == set(
        menu.get_column("family")
    )


def test_an_unknown_label_is_refused():
    with pytest.raises(ValueError, match="unknown labels"):
        model_request_catalog("linear", labels=["fwd_ret_nonesuch"])


def test_an_undeclared_configuration_is_refused():
    with pytest.raises(ValueError, match="not declared"):
        model_request_catalog("linear", labels=[PRIMARY], config_names=["ridge_a_nonesuch"])


def test_a_family_no_label_declares_is_refused():
    with pytest.raises(ValueError, match="no declared requests"):
        model_request_catalog("latent_factors", labels=["fwd_dir_5d"])


def test_a_partial_canonical_surface_is_refused():
    # 中文说明
    # 这项检查防止规范运行在未覆盖菜单全部条目时发布结果。
    """The guard that stops a canonical run publishing a population short of its menu."""
    complete = model_request_catalog("linear")
    partial = complete.head(complete.height - 1)
    with pytest.raises(ValueError, match="complete declared request surface"):
        require_complete_canonical_requests(partial, family="linear", execution_tier="canonical")


def test_a_partial_surface_is_allowed_under_preview():
    complete = model_request_catalog("linear")
    require_complete_canonical_requests(complete.head(1), family="linear", execution_tier="preview")


def test_the_complete_surface_passes_canonically():
    complete = model_request_catalog("linear")
    require_complete_canonical_requests(complete, family="linear", execution_tier="canonical")


def test_a_label_that_declares_no_such_family_blames_the_label_not_the_name():
    # 中文说明
    # 这是与上述缺陷相反的情况，由第一次修复该缺陷时引入。
    #
    # 三个收益率标签都声明了 `pca`，因此如果在这里把错误归咎于配置名，
    # 读者就会去找一个并不存在的拼写错误。真正的原因是
    # `fwd_dir_5d` 根本没有声明潜在因子。目前没有笔记本调用这个模块，
    # `11a_pca.py` 走的是 `case_studies.utils.latent_factors.case_study`，
    # 因此这里用测试固定报错信息，以备将来有笔记本调用。
    """The mirror of the defect above, which the first fix for it introduced.

    `pca` is declared on all three return labels, so blaming the configuration name
    here would send a reader hunting a typo that does not exist. The cause is that
    `fwd_dir_5d` declares no latent factors at all. No notebook reaches this module
    today - `11a_pca.py` goes through `case_studies.utils.latent_factors.case_study` -
    so what is pinned here is the message, against the day one does.
    """
    with pytest.raises(ValueError, match="no declared requests for 'latent_factors'"):
        model_request_catalog("latent_factors", labels=["fwd_dir_5d"], config_names=["pca"])


def test_an_undeclared_name_names_the_labels_it_was_checked_against():
    with pytest.raises(ValueError, match="not declared") as excinfo:
        model_request_catalog("latent_factors", labels=[PRIMARY], config_names=["no_such_factor"])
    message = str(excinfo.value)
    assert "latent_factors" in message
    assert PRIMARY in message
    assert "no_such_factor" in message


def test_a_label_that_declares_a_different_family_is_skipped_not_refused():
    # 中文说明
    # 遇到标签未声明的模型族时，跳过该组合，不拒绝整个请求。
    #
    # `published_labels()` 包含 `fwd_dir_5d`，该标签声明了 linear 和 gbm，却没有声明
    # 潜在因子。因此，任何传入完整标签集的调用都会遇到这种混合情况：
    # 有些标签声明了该模型族，有些没有。如果将跳过改为拒绝，
    # 这样的调用就无法成功。此前测试只固定了拒绝分支的行为。
    """A family the label does not declare is skipped, not refused.

    `published_labels()` includes `fwd_dir_5d`, which declares linear and gbm but no
    latent factors, so the mixed case - some labels declaring the family, some not - is
    what any caller passing the full label set gets. Tightening the skip into a refusal
    would make that call impossible. Only the refusal side was pinned before this.
    """
    catalog = model_request_catalog(
        "latent_factors", labels=[PRIMARY, "fwd_dir_5d"], config_names=["pca"]
    )
    assert catalog.get_column("label").to_list() == [PRIMARY]
    assert catalog.get_column("config_name").to_list() == ["pca"]


def test_the_default_latent_factor_call_spans_only_the_declaring_labels():
    # 中文说明
    # 按实际调用方式测试同一路径，完全不传 labels 参数。
    """The same path as it is actually taken, with no labels argument at all."""
    catalog = model_request_catalog("latent_factors", config_names=["pca"])
    declaring = set(catalog.get_column("label"))
    assert declaring == {"fwd_ret_5d", "fwd_ret_10d", "fwd_ret_risk_adj_5d"}
    assert not declaring & {"fwd_dir_5d", "fwd_dir_10d"}


def test_an_empty_configuration_selection_names_itself():
    # 中文说明
    # 过去传入 `config_names=[]` 时，报错信息会误称该模型族未声明任何请求。
    """`config_names=[]` used to be reported as the family declaring nothing."""
    with pytest.raises(ValueError, match="config_names is empty"):
        model_request_catalog("linear", labels=[PRIMARY], config_names=[])


def test_an_empty_label_list_means_every_published_label():
    # 中文说明
    # 用测试固定此处与 `config_names=[]` 有意采用的不同处理方式。
    #
    # 本案例研究的六个模型笔记本都用 `LABELS = []` 表示“全部”，不过
    # 每个笔记本都会在调用前用 `LABELS or None` 将其转换，因此没有笔记本会走到
    # 这个分支。保留该分支是为了与参数单元格的约定一致。
    # 空的 `config_names` 只会作为代码中的字面量出现，不能套用这项约定，
    # 因此前者扩展为全部标签，后者则被拒绝。
    """The asymmetry with `config_names=[]`, pinned so it stays deliberate.

    This case study's six model notebooks leave `LABELS = []` to mean "all", though
    each converts it with `LABELS or None` before calling, so no notebook reaches
    this branch - it exists for consistency with that parameters-cell convention.
    An empty `config_names` cannot be that convention, being only ever a literal in
    code, so one is widened and the other refused.
    """
    assert model_request_catalog("linear", labels=[]).equals(model_request_catalog("linear"))


def test_the_wrappers_route_to_the_shared_implementation():
    # 中文说明
    # 这里只测试案例研究与共享实现的绑定关系。检查本身的行为由共享测试文件验证。
    #
    # `tests/test_research_declared_menu_coverage.py` 已经断言了本案例研究中
    # 被排除条目所在数据框的内容。在这里重复断言，会多出一份
    # 可能单独过时的副本。
    """Only the case-study binding. The guard's behaviour is the shared file's to prove.

    `tests/test_research_declared_menu_coverage.py` already asserts what the excluded
    frame contains for this case study; repeating it here would be a second copy that
    goes stale independently.
    """
    from case_studies.research import configured_model_menu as shared_menu
    from case_studies.research import require_declared_menu_coverage as shared_coverage

    assert configured_model_menu().equals(shared_menu(CASE_STUDY_NAME))
    assert require_declared_menu_coverage(_covered(), unfitted=UNFITTED).equals(
        shared_coverage(_covered(), case_study=CASE_STUDY_NAME, unfitted=UNFITTED)
    )
