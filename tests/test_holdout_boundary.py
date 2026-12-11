# 中文说明
# 检查特征选择笔记本是否只在留出期之前开展开发分析。
#
# 特征选择、稳健性扫描和特征评估都属于开发阶段的决策，不能参考封存的留出期（``case_studies/etfs/config/setup.yaml`` 中的 ``evaluation.holdout_start``），这也是 ``06_strategy_definition/02_cv_foundations`` 所讲的规则。重新生成选择产物需要下载完整数据，所以此处静态检查源码：各笔记本必须从 ``setup.yaml`` 读取留出边界，并在首次计算 IC *之前*按该边界过滤。
"""Gate: feature-selection notebooks must scope development analysis pre-holdout.

Feature selection, robustness sweeps, and feature evaluation are development
decisions; the sealed holdout (``case_studies/etfs/config/setup.yaml`` ->
``evaluation.holdout_start``) must not inform them (the rule taught in
``06_strategy_definition/02_cv_foundations``). Regenerating the selection
artifacts requires the full data downloads, so this test statically checks the
notebook sources instead: each must read the holdout boundary from
``setup.yaml`` and apply the holdout filter *before* its first IC computation.
"""

from __future__ import annotations

import ast
import re
from datetime import date
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
SETUP_YAML = REPO_ROOT / "case_studies" / "etfs" / "config" / "setup.yaml"

# 元组存放笔记本源文件和标记首次计算 IC 的标识符。过滤必须在该标记之前执行，确保 IC 排名、BH-FDR 发现、稳定性选择和重要性排名均看不到留出期行。
HOLDOUT_SCOPED_NOTEBOOKS = [
    ("08_financial_features/05_feature_selection.py", "ic_by_date"),
    ("08_financial_features/06_robustness_sensitivity.py", "def compute_momentum_ic_series"),
    ("case_studies/etfs/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/etfs/05_evaluation.py", "ic_series_data = {feat"),
    ("case_studies/crypto_perps_funding/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/cme_futures/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/fx_pairs/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/us_firm_characteristics/02_labels.py", "cross_sectional_ic_series("),
    (
        "case_studies/sp500_equity_option_analytics/02_labels.py",
        "cross_sectional_ic_series(",
    ),
    ("case_studies/sp500_options/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/nasdaq100_microstructure/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/us_equities_panel/02_labels.py", "cross_sectional_ic_series("),
    ("case_studies/us_equities_panel/03_financial_features.py", "ic_results[feat] = "),
]


def load_holdout_start() -> str:
    setup = yaml.safe_load(SETUP_YAML.read_text())
    return setup["evaluation"]["holdout_start"]


def test_setup_yaml_declares_sealed_holdout() -> None:
    # 中文说明
    # 留出窗口应已声明、采用 ISO 日期格式且非空。
    """The holdout window is declared, ISO-formatted, and non-empty."""
    setup = yaml.safe_load(SETUP_YAML.read_text())
    holdout_start = date.fromisoformat(setup["evaluation"]["holdout_start"])
    holdout_end = date.fromisoformat(setup["evaluation"]["holdout_end"])
    assert holdout_start < holdout_end


@pytest.mark.parametrize(
    ("rel_path", "first_ic_marker"),
    HOLDOUT_SCOPED_NOTEBOOKS,
    ids=[rel_path for rel_path, _ in HOLDOUT_SCOPED_NOTEBOOKS],
)
def test_holdout_filter_precedes_first_ic_computation(rel_path: str, first_ic_marker: str) -> None:
    source = (REPO_ROOT / rel_path).read_text()

    # 边界必须来自 setup.yaml，避免硬编码值随时间偏离案例配置。
    assert "setup.yaml" in source, f"{rel_path}: holdout boundary must be read from setup.yaml"
    assert "holdout_start" in source, (
        f"{rel_path}: must read evaluation.holdout_start from setup.yaml"
    )

    ic_pos = source.find(first_ic_marker)
    assert ic_pos != -1, (
        f"{rel_path}: first-IC marker {first_ic_marker!r} not found — "
        "update HOLDOUT_SCOPED_NOTEBOOKS if the notebook was restructured"
    )

    # 要求确实将某个值与边界作比较。各本都在开头将 setup.yaml 中的值绑定给 `HOLDOUT_START`；若只搜索名称，即使删掉整个封存过滤，也会因为赋值在 IC 前面而通过。
    #
    # 有些笔记本通过 `end_date = min(END_DATE, HOLDOUT_START)` 缩减范围，再以 `end_date` 作过滤，这同样有效。因此沿赋值追踪源自边界的值，也接受使用这些派生值的比较。
    tree = ast.parse(source)
    tainted = {"HOLDOUT_START", "holdout_start_dt", "holdout_start"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        referenced = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
        if referenced & tainted:
            tainted |= {t.id for t in node.targets if isinstance(t, ast.Name)}

    seal_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & tainted
    ]
    assert seal_lines, (
        f"{rel_path}: the holdout boundary is bound but never compared against. The seal must "
        "be an applied filter — `.filter(pl.col('_label_end') < HOLDOUT_START)` or a narrowed "
        "end date — not merely a constant read from setup.yaml"
    )
    ic_line = source.count("\n", 0, ic_pos) + 1
    assert min(seal_lines) < ic_line, (
        f"{rel_path}: the holdout filter must be applied before the first IC "
        f"computation so selection decisions never see the sealed holdout "
        f"(earliest comparison at line {min(seal_lines)}, first IC at line {ic_line})"
    )


# 下列笔记本读取覆盖整个样本的标签序列，因而必须按标签实现的结束点清除越界行。仅过滤 ``timestamp < holdout_start`` 看似封存，其实最后 ``horizon`` 个留出前日期的远期标签仍会使用留出期价格，后面的 IC 排名和 BH-FDR 仍将看到留出信息。
#
# ``08_financial_features`` 中的同类笔记本有意未列入清单。它们先截断价格表，再用截断后的价格计算远期收益，因此边界处的行会得到空值并被剔除。这种机制同样有效，对这些笔记本强制检查此处的清除机制会造成误判。另有七个案例尚未审查过这类泄漏，每审完一个，就将其相应笔记本加入清单。
#
# ``case_studies/etfs/03_financial_features.py`` 曾列在这些清单中，如今已全部移出。``rules/stages/03-financial-features.md`` 从阶段 03 移除了 IC 筛查，因此该笔记本不再读取标签，也就没有需要据以清除观测的标签结束点。它通过另一种检查来验证封存效果：排除留出期数据后重建面板，要求每个输出特征值都与完整构建的结果一致。
#
# ``case_studies/us_firm_characteristics/02_labels.py`` 也有意未列入，而且这是唯一一个因数据本身的性质而省略、并非尚待审查的案例。Chen-Pelger-Zhu 发布的数据将 t-1 月末观测到的特征与 t 月实现的收益配对，并用 t 月标记该行。因此，该行标签在自身时间戳上就已实现，标签结束点就是信号日期。笔记本据此确定结束点并用它过滤。如果为了满足下方的模式而给时间戳加上一个预测跨度，就会额外清除一个本已满足封存条件的月份，还会丢掉每家公司的最后一条观测，无论它落在哪个月。这个对齐关系经过了实测：02_labels 计算短期反转特征 ``ST_REV`` 与三个候选滞后位置上标签的相关性，只有上一行的收益体现了这一关系。
LABEL_ENDPOINT_PURGED_NOTEBOOKS = [
    "case_studies/us_equities_panel/02_labels.py",
    "case_studies/etfs/02_labels.py",
    "case_studies/etfs/05_evaluation.py",
    "case_studies/crypto_perps_funding/02_labels.py",
    "case_studies/cme_futures/02_labels.py",
    "case_studies/fx_pairs/02_labels.py",
    "case_studies/sp500_equity_option_analytics/02_labels.py",
    "case_studies/sp500_options/02_labels.py",
    "case_studies/nasdaq100_microstructure/02_labels.py",
]

# 上述四本中只有 etfs/05 使用全市场日历，其他三本按证券分别推导结束点。仅在边界前的标签窗口内没有证券缺失交易日时，两者才等价。这是数据属性，须实测：``test_the_two_purges_agree_on_the_shipped_label_panel`` 在标签面板上运行两种过滤并核对行完全相同；``test_a_gapped_calendar_separates_the_two_purges`` 则构造两者结果不同的面板，避免测试无条件通过。99 只 ETF 中有 58 只因上市较晚而未覆盖整个面板的每个交易日，故豁免依据是边界处实测等价。将 05 也改为逐证券形式可免去这种数据依赖，但修改 05 后需以较新特征版本重新执行案例的评估，因此暂缓。``entity_col`` 指明结束点只能在该实体列内移动，九个案例中七个使用 ``symbol``，cme_futures 使用 ``product``。``sp500_equity_option_analytics/02_labels`` 有意不列入：实体是证券（``sec_id``）；兼并或拆分后同一代码可能分配给另一家公司，而新证券的 ``adj_factor`` 会重新开始。若在 ``symbol`` 内移动，正会导致清理不足。它已列入前两个检查机制的清单。``nasdaq100_microstructure/02_labels`` 也只列于前两份清单。日内标签不能跨夜，故实体键为 ``["symbol", "session_date"]``，通过 ``.over(GROUP_COLS)`` 推导结束点。下方正则只认识一个带引号的列名，不能表达复合键；列入将误报一个更严格的封存。``etfs/03_financial_features`` 原在按移位结束点清理时列入，但公开工单 #447 将它改为排除留出期后重建整个面板、比对全部 57 列。检查移位结束点的源码模式无法识别这一机制，因此另由下方 ``RECONSTRUCTION_SEALED_NOTEBOOKS`` 检查阶段 03 重建，目前九本中已有八本在该表。``sp500_options/02_labels`` 不列入的理由与 ``etfs/05`` 相反：其结束点就是准确的结算或退出日。持有至到期的标签按合约到期日结算，固定期限变体用往返交易产物记录的退出交易日，所以 ``_label_end`` 是逐笔实际实现日。笔记本会用按声明跨度平移面板日历的结果核对所记退出日，对应上面 ``test_holdout_purge_is_on_the_label_endpoint`` 的匹配。``us_equities_panel/02_labels`` 同样列于前两表却不列于第三表：直接在该股票自身序列中查下一个编号的交易日，将实体边界放进连接键；某股票若错过该收盘日便得不到结束点，而非延至更晚日期。这符合逐证券要求，但下方正则也无法表达。
PER_SYMBOL_ENDPOINT_NOTEBOOKS = [
    ("case_studies/etfs/02_labels.py", "symbol"),
    ("case_studies/crypto_perps_funding/02_labels.py", "symbol"),
    ("case_studies/cme_futures/02_labels.py", "product"),
    ("case_studies/fx_pairs/02_labels.py", "symbol"),
]


def test_us_equities_panel_03_restricts_the_evaluation_on_the_label_endpoint() -> None:
    # 中文说明
    # ``us_equities_panel/03_financial_features`` 须单独检查。
    #
    # 它应列入 ``HOLDOUT_SCOPED_NOTEBOOKS``，却不能列入 ``LABEL_ENDPOINT_PURGED_NOTEBOOKS``。缩尾图用 ``filter(pl.col("timestamp") < HOLDOUT_START)`` 从开发行求反事实边界，按日期求分位数并不越界，但后一清单的泄漏过滤正则会误拒。
    #
    # 只列入有范围约束的清单仍不足够。引入该检查的提交在评审时已指出：仅缩尾比较本身就会在 IC 前使用 ``HOLDOUT_START``，即便完全删除标签结束点限制也能通过。这里必须核实真正的机制：由标签跨度推导结束点，并在任何 IC 计算前用它限制评估数据。
    """``us_equities_panel/03_financial_features`` needs its own check, not a list entry.

    It belongs in ``HOLDOUT_SCOPED_NOTEBOOKS`` and cannot join
    ``LABEL_ENDPOINT_PURGED_NOTEBOOKS``: the winsorization figure draws a
    counterfactual bound from development rows with
    ``filter(pl.col("timestamp") < HOLDOUT_START)``, which is a per-date quantile
    that crosses no boundary but which that list's leaky-filter regex would reject.

    Membership of the scoped list alone is a vacuous gate here, and this test exists
    because the review of the commit that added it said so: the winsorization
    comparison against ``HOLDOUT_START`` precedes the first IC computation on its own,
    so deleting the endpoint restriction entirely would leave that check green. What
    has to hold is the mechanism -- the endpoint comes from the label's own horizon,
    the evaluation frame is restricted on it, and that happens before any IC is
    computed.
    """
    rel_path = "case_studies/us_equities_panel/03_financial_features.py"
    source = (REPO_ROOT / rel_path).read_text()

    assert re.search(r"pl\.col\(\"session\"\)\s*-\s*horizon", source), (
        f"{rel_path}: the label endpoint must be looked up at the session numbered "
        "PRIMARY_HORIZON higher, as 02_labels writes it, not read off the next row"
    )
    assert "rows_sessions_ahead(raw_df, PRIMARY_HORIZON)" in source, (
        f"{rel_path}: the endpoint must be derived for the declared primary horizon, "
        "not for a bare integer that can drift from setup.yaml"
    )

    restriction = source.find('.filter(pl.col("_label_end") < HOLDOUT_START)')
    assert restriction != -1, (
        f"{rel_path}: the evaluation frame must be restricted to rows whose label "
        "window closes strictly before the holdout. A filter on the observation date "
        "reads holdout prices while appearing not to."
    )
    first_ic = source.find("ic_results[feat] = ")
    assert first_ic != -1, f"{rel_path}: first-IC marker not found -- update this test"
    assert restriction < first_ic, (
        f"{rel_path}: the endpoint restriction must be applied before the first IC "
        f"computation (restriction at char {restriction}, first IC at {first_ic})"
    )


@pytest.mark.parametrize("rel_path", LABEL_ENDPOINT_PURGED_NOTEBOOKS, ids=lambda p: p)
def test_holdout_purge_is_on_the_label_endpoint(rel_path: str) -> None:
    # 中文说明
    # 针对 2026-07-21 回退问题的回归检查。
    #
    # ``test_holdout_filter_precedes_first_ic_computation`` 只查看字符串 ``holdout_start`` 是否出现在首个 IC 计算前，所以仅按信号日期过滤也能通过。这使得从 ``03_financial_features`` 删除封存后，测试连续五天仍成功。这里检查真正机制：按标签跨度移动日历得到结束点，并用它过滤评估表。
    """Regression gate for the 2026-07-21 revert.

    ``test_holdout_filter_precedes_first_ic_computation`` passes on a bare
    signal-date filter -- it only checks that the string ``holdout_start``
    appears before the first IC computation. That is why the seal could be
    removed from ``03_financial_features`` and stay green for five days. This
    test checks the mechanism instead: the label endpoint is derived by shifting
    the calendar by the label horizon, and the evaluation frame is filtered on
    that endpoint.
    """
    source = (REPO_ROOT / rel_path).read_text()

    assert "_label_end" in source, (
        f"{rel_path}: no label-endpoint column. Purge on the endpoint of the "
        "forward-label window (shift the dense calendar by the label horizon), "
        "not on the signal date -- see case_studies/etfs/05_evaluation.py"
    )
    # 有两种方法可以按声明的跨度找到一行观测的标签结束点，第二种适用范围更广。按行移位只有在该实体于标签窗口内的每个交易日都交易时才正确。查找交易日编号比当前编号大 `horizon` 的那一行，则无论窗口内是否缺过交易日都正确。如果该实体在目标交易日没有观测，就查不到结果，也就不会误取更晚的日期。``us_equities_panel/02_labels`` 在修复交易日计数后采用了第二种方法，因此这里的模式接受两种写法，但仍拒绝直接写入整数字面量，因为它可能与 setup.yaml 声明的跨度不一致。
    assert re.search(
        r"\.shift\(-\s*[A-Za-z_]*horizon|pl\.col\(\"session\"\)\s*-\s*[A-Za-z_]*horizon",
        source,
        re.IGNORECASE,
    ), (
        f"{rel_path}: the label endpoint must be moved by the declared label horizon - by a "
        "shift of the entity's rows or by a lookup on the session counter - and not by a bare "
        "integer that can drift from the label config"
    )

    # 结束点必须实际用于筛选数据框。
    assert re.search(r"filter\(\s*pl\.col\(\"_label_end\"\)\s*<", source) or re.search(
        r"filter\(\s*pl\.col\(\"timestamp\"\)\s*<=\s*last_signal_date", source
    ), (
        f"{rel_path}: the label endpoint is computed but never filtered on. "
        "The evaluation frame must be restricted to signal dates whose label "
        "window closes strictly before the holdout."
    )

    # ……同时还必须移除会造成泄漏的过滤条件。缺少这项检查时，即使推导出 `last_signal_date` 后始终不用它，也能通过上面的断言。这样就可能重现 2026-07-21 那次回退所涉及的状态。
    leaky = re.search(
        r"filter\(\s*pl\.col\(\"timestamp\"\)\s*<=?\s*(?:date\.fromisoformat\()?"
        r"[A-Za-z_]*holdout_start",
        source,
        re.IGNORECASE,
    )
    assert leaky is None, (
        f"{rel_path}: found a signal-date filter against the holdout boundary "
        f"({leaky.group(0) if leaky else ''!r}). That filter looks sealed and is "
        "not -- the forward labels of the last `horizon` dates it keeps are "
        "computed from holdout prices. Filter on the label endpoint instead."
    )


def test_selected_features_artifact_stops_before_holdout() -> None:
    # 中文说明
    # 若本机重新生成了第 8 章的选择产物，其特征面板不得延伸进封存的留出期。
    """If the Ch8 selection artifact has been regenerated locally, its feature
    panel must not extend into the sealed holdout."""
    pl = pytest.importorskip("polars")

    # 05_feature_selection.py 中 get_output_dir(8, "feature_selection") 对应的正式位置为 {chapter_dir}/output/{strategy_id}/。
    artifact = (
        REPO_ROOT
        / "08_financial_features"
        / "output"
        / "feature_selection"
        / "features_selected.parquet"
    )
    if not artifact.exists():
        pytest.skip("selection artifact not generated locally (requires full data)")

    holdout_start = date.fromisoformat(load_holdout_start())
    max_ts = pl.scan_parquet(artifact).select(pl.col("timestamp").max()).collect().item()
    assert max_ts is not None
    max_date = max_ts.date() if hasattr(max_ts, "date") else max_ts
    assert max_date < holdout_start, (
        f"features_selected.parquet extends to {max_date}, at/after the sealed "
        f"holdout start {holdout_start} — feature selection saw holdout data"
    )


def _declared_parameters(notebook: str) -> dict:
    # 中文说明
    # 返回笔记本 `parameters` 单元格中的字面参数赋值。
    #
    # 应解析而非做文本匹配。笔记本现使用共享研究接口，设备策略位于 ``OVERRIDES`` 映射中，不再是模块常量 ``TRAIN_DEVICE``。若检查旧写法，测到的只是某行如何拼写。
    """Return the literal parameter assignments from a notebook's `parameters` cell.

    Parsed rather than matched as text. These notebooks moved onto the shared research boundary,
    where the device policy is one entry in an ``OVERRIDES`` mapping instead of a ``TRAIN_DEVICE``
    module constant, and a substring assertion on the old spelling passes or fails on how the line
    is written rather than on what it declares.
    """
    path = REPO_ROOT / "case_studies" / "crypto_perps_funding" / f"{notebook}.py"
    declared: dict = {}
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        try:
            declared[node.targets[0].id] = ast.literal_eval(node.value)
        except ValueError:
            continue
    return declared


def _plans_through_shared_boundary(notebook: str) -> bool:
    # 中文说明
    # 笔记本经共享接口构建运行时返回 True。
    """True when the notebook builds its run through the shared boundary rather than by hand."""
    path = REPO_ROOT / "case_studies" / "crypto_perps_funding" / f"{notebook}.py"
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "research_workflow" in node.module:
            if {"plan_model_catalog", "run_model_plan"} & {a.name for a in node.names}:
                return True
        # 因果笔记本使用同一接口的另一入口
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "causal"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "study"
        ):
            return True
    return False


def _guards_executed_identity(notebook: str) -> bool:
    # 中文说明
    # 笔记本拒绝规格与自身解析结果不一致的运行结果时返回 True。
    """True when the notebook refuses a result whose spec differs from the one it resolved."""
    path = REPO_ROOT / "case_studies" / "crypto_perps_funding" / f"{notebook}.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Compare) or not isinstance(node.ops[0], ast.NotEq):
            continue
        rendered = ast.unparse(node)
        if "spec" in rendered and rendered.count(".spec") == 2:
            return True
    return False


def test_crypto_dml_plans_through_the_boundary_that_seals_the_holdout() -> None:
    # 中文说明
    # DML 运行的样本与标识必须来自共享接口。
    #
    # 过去检查笔记本源码中五项标识：`ESTIMATOR_CONTRACT`、`modeling_input_fingerprint`、`INPUT_FINGERPRINT` 和两处行内留出期比较。这五处现在均已移除，因为笔记本通过 `plan_model_catalog` / `run_model_plan` 规划，原先手写的折划分与留出封存已由共享接口负责；上面的测试检查实际解析的折，而非原文字面形式。
    #
    # 本笔记本仍需满足的要求是，不应自行重复执行上述逻辑。
    """The DML run must take its sample and its identity from the shared boundary.

    It used to assert five identifiers in this notebook's source - `ESTIMATOR_CONTRACT`,
    `modeling_input_fingerprint`, `INPUT_FINGERPRINT`, and two inline holdout comparisons. None of
    them exists here any more: the notebook plans through `plan_model_catalog` / `run_model_plan`,
    and the fold geometry and holdout seal those five lines hand-rolled are now the boundary's,
    exercised by the fold tests above against the resolved splits rather than against the text.

    What still has to be true of this notebook is that it does not do any of it itself.
    """
    assert _plans_through_shared_boundary("11_causal_dml")

    declared = _declared_parameters("11_causal_dml")
    assert declared["EXECUTION_TIER"] == "canonical"
    assert declared["PREVIEW_REDUCTIONS"] == {}, (
        "a committed notebook must declare no reductions; a preview supplies them"
    )
    assert _guards_executed_identity("11_causal_dml"), (
        "the notebook must refuse a result whose spec differs from the one it resolved - the "
        "identity binding the removed input-fingerprint assertions stood for"
    )


def test_crypto_folds_purge_the_24h_buffer_the_variant_label_configures() -> None:
    # 中文说明
    # ``fwd_ret_24h`` 的各折在训练和验证之间保留 24 小时。
    #
    # 被替代的保护规则直接从笔记本源码读取清理逻辑。两本模型笔记本现均从共享接口取得折，因此应在真正决定它的地方检查：配置缓冲须传入 ``generate_cv_splits``，且各折均不得看到结果窗口延伸到封存留出期的标签。
    """``fwd_ret_24h`` folds leave 24 hours between training and validation.

    The guard this replaces read the purge out of the notebook's own source. Both
    model notebooks now take their folds from the shared boundary, so the property
    is checked where it is decided: the configured buffer must reach
    ``generate_cv_splits``, and no fold may see a label whose outcome window
    reaches into the sealed holdout.
    """
    import pandas as pd
    import polars as pl

    from utils.cv_splits import generate_cv_splits
    from utils.modeling import resolve_label_buffer

    case_study = "crypto_perps_funding"
    root = REPO_ROOT / "case_studies" / case_study
    setup = yaml.safe_load((root / "config" / "setup.yaml").read_text())
    buffer = resolve_label_buffer(case_study, "fwd_ret_24h", setup)
    assert buffer == "24H"

    holdout_start = pd.Timestamp(setup["evaluation"]["holdout_start"])
    horizon = pd.Timedelta(buffer.lower())  # pandas 已弃用大写单位名
    timeline = pl.DataFrame(
        {"timestamp": pd.date_range("2019-01-01", holdout_start, freq="8h", inclusive="left")}
    )
    splits = generate_cv_splits(
        timeline,
        case_study_id=case_study,
        label_buffer=buffer,
        outcome_horizon=buffer,
    )
    assert splits

    for split in splits:
        train_end = pd.Timestamp(split["train_end"])
        val_start = pd.Timestamp(split["val_start"])
        val_end = pd.Timestamp(split["val_end"])
        assert val_start - train_end >= horizon, (
            f"fold {split['fold']} leaves {val_start - train_end} between training and "
            f"validation, less than the {buffer} the label needs"
        )
        assert val_end + horizon <= holdout_start, (
            f"fold {split['fold']} validates to {val_end}, whose 24-hour outcome window "
            f"reaches past the sealed holdout start {holdout_start.date()}"
        )


def test_crypto_tabm_requires_cuda_and_plans_through_the_boundary() -> None:
    # 中文说明
    # TABM 网格只能用 GPU，而且必须在运行器实际读取的位置声明。
    #
    # 设备策略已从模块常量 `TRAIN_DEVICE` 转入共享接口解析的 `OVERRIDES` 映射。因此此处读取声明的实际值。
    """The TABM grid must be GPU-only, and must say so where the runner reads it.

    The device policy moved from a `TRAIN_DEVICE` module constant into the `OVERRIDES` mapping the
    shared boundary resolves, so this reads the declaration rather than the spelling of the line.
    """
    declared = _declared_parameters("08_tabular_dl")
    assert declared["OVERRIDES"]["device"] == "cuda"
    assert declared["OVERRIDES"]["class_weight"] == "balanced"
    assert _plans_through_shared_boundary("08_tabular_dl")


def test_crypto_lstm_requires_cuda_and_plans_through_the_boundary() -> None:
    # 中文说明
    # LSTM 网格只能用 GPU，而且必须在运行器实际读取的位置声明。
    #
    # 设备策略已从模块常量 `TRAIN_DEVICE` 转入共享接口解析的 `OVERRIDES` 映射。因此此处读取声明的实际值。
    """The LSTM grid must be GPU-only, and must say so where the runner reads it.

    The device policy moved from a `TRAIN_DEVICE` module constant into the `OVERRIDES` mapping the
    shared boundary resolves, so this reads the declaration rather than the spelling of the line.
    """
    declared = _declared_parameters("09_dl_lstm")
    assert declared["OVERRIDES"]["device"] == "cuda"
    assert _plans_through_shared_boundary("09_dl_lstm")


def test_crypto_tcn_requires_cuda_and_plans_through_the_boundary() -> None:
    # 中文说明
    # TCN 网格只能用 GPU，而且必须在运行器实际读取的位置声明。
    #
    # 设备策略已从模块常量 `TRAIN_DEVICE` 转入共享接口解析的 `OVERRIDES` 映射。因此此处读取声明的实际值。
    """The TCN grid must be GPU-only, and must say so where the runner reads it.

    The device policy moved from a `TRAIN_DEVICE` module constant into the `OVERRIDES` mapping the
    shared boundary resolves, so this reads the declaration rather than the spelling of the line.
    """
    declared = _declared_parameters("10_dl_tcn")
    assert declared["OVERRIDES"]["device"] == "cuda"
    assert _plans_through_shared_boundary("10_dl_tcn")


@pytest.mark.parametrize(
    ("rel_path", "entity_col"),
    PER_SYMBOL_ENDPOINT_NOTEBOOKS,
    ids=[rel_path for rel_path, _ in PER_SYMBOL_ENDPOINT_NOTEBOOKS],
)
def test_label_endpoint_is_derived_per_symbol(rel_path: str, entity_col: str) -> None:
    # 中文说明
    # 结束点须与标签生成器相同，在每个标的内部移动。
    #
    # 只有每个标的都参加每个交易日时，全市场截止点才等价。若某标的错过一个交易日，其自身标签窗口会晚于市场结束点结束，有可能进入留出期。
    """The endpoint must be shifted within symbol, as the label generator does.

    A market-wide cutoff is only equivalent while every symbol trades every
    session. A symbol that misses one would have its own label window end later
    than the market-wide endpoint, and reach into the holdout.
    """
    source = (REPO_ROOT / rel_path).read_text()
    # 模式必须明确绑定 `_label_end`。否则 02_labels 中标签生成器自身的 `close.shift(-horizon).over("symbol")` 就足以匹配，即使删除结束点推导，测试仍会通过。这正是 2026-07-21 回退未被检出的空检查问题。
    assert re.search(
        r"\.shift\(-\s*[A-Za-z_]*horizon\s*\)\s*\.over\(\s*\"" + entity_col + r"\"\s*\)"
        r"\s*\.alias\(\s*\"_label_end\"\s*\)",
        source,
        re.IGNORECASE,
    ), (
        f"{rel_path}: the label endpoint must be derived as shift(-horizon)"
        f'.over("{entity_col}").alias("_label_end"), matching 02_labels; a market-wide '
        "cutoff under-purges an entity with a gapped calendar"
    )


# 将笔记本实际使用的两种清理方法分别写出，让 05 豁免所依据的等价性可以执行验证。


def _kept_market_wide(label_df, horizon: int, holdout_start: date) -> set[tuple]:
    # 中文说明
    # ``05_evaluation``：全市场共用一套日历，再按日期截断。
    """``05_evaluation``: one calendar for the whole market, then a date cutoff."""
    import polars as pl

    last_signal_date = (
        label_df.select("timestamp")
        .unique()
        .sort("timestamp")
        .with_columns(pl.col("timestamp").shift(-horizon).alias("_label_end"))
        .filter(pl.col("_label_end") < holdout_start)["timestamp"]
        .max()
    )
    kept = label_df.filter(pl.col("timestamp") <= last_signal_date)
    return set(zip(kept["timestamp"].to_list(), kept["symbol"].to_list()))


def _kept_per_symbol(label_df, horizon: int, holdout_start: date) -> set[tuple]:
    # 中文说明
    # ``03_financial_features``：逐标的使用各自的标签窗口。
    """``03_financial_features``: each symbol's own label window."""
    import polars as pl

    kept = (
        label_df.sort(["symbol", "timestamp"])
        .with_columns(pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end"))
        .filter(pl.col("_label_end") < holdout_start)
    )
    return set(zip(kept["timestamp"].to_list(), kept["symbol"].to_list()))


def test_a_gapped_calendar_separates_the_two_purges() -> None:
    # 中文说明
    # 缺少这项检验，下面的等价性测试可能对任意面板都通过。
    #
    # ``GAPPED`` 在边界前四个交易日停牌，进入留出期后才恢复，因此 01-02 起的标签窗口到 01-09 才结束，已经越界。市场日历却认为 01-02 的窗口在 01-05 结束，会错误保留该行。
    """Without this, the equivalence test below could pass on any panel at all.

    ``GAPPED`` stops trading four sessions before the boundary and resumes inside
    the holdout, so its label window from 01-02 closes on 01-09 -- inside. The
    market-wide cutoff keeps that row because the market's own calendar closes
    01-02's window on 01-05.
    """
    pl = pytest.importorskip("polars")
    holdout_start = date(2020, 1, 8)
    horizon = 3
    dense = [date(2020, 1, day) for day in range(1, 11)]
    gapped = [date(2020, 1, day) for day in (1, 2, 3, 4, 9, 10)]
    label_df = pl.DataFrame(
        {
            "timestamp": dense + gapped,
            "symbol": ["DENSE"] * len(dense) + ["GAPPED"] * len(gapped),
        }
    )

    market_wide = _kept_market_wide(label_df, horizon, holdout_start)
    per_symbol = _kept_per_symbol(label_df, horizon, holdout_start)

    assert per_symbol < market_wide, (
        "the gapped calendar must make the two purges disagree, or the "
        "equivalence check on the real panel proves nothing"
    )
    under_purged = market_wide - per_symbol
    assert (date(2020, 1, 2), "GAPPED") in under_purged
    # 对市场截止保留而逐标的清除删除的每一行，其自身标签窗口均在边界当日或以后才结束，这就是泄漏。
    with_endpoints = label_df.sort(["symbol", "timestamp"]).with_columns(
        pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end")
    )
    endpoints = {
        (timestamp, symbol): endpoint for timestamp, symbol, endpoint in with_endpoints.iter_rows()
    }
    for row in under_purged:
        endpoint = endpoints[row]
        assert endpoint is None or endpoint >= holdout_start


def evaluation_notebook_label() -> tuple[str, int]:
    # 中文说明
    # ``05_evaluation`` 实际使用的标签文件及跨度。
    #
    # 05 过去对二者都硬编码，本辅助函数曾读取那两个字面值，使后面的等价检查采用笔记本实际使用的值。如今标签取自 ``setup.yaml``，跨度取自 ``resolve_label_buffer``，配置变化会同时反映到笔记本。
    #
    # 因而检查重点也要随之改变。风险在于 05 对案例已不再选择的标签进行清理。只要 05 将两项都真正绑至配置，这种错误便不会发生。因此先检查绑定结构，再按相同方式解析值；调用者还会把按缓冲推导的跨度与标签名暗示的跨度比较，因为这两个独立配置项仍可能因拼写错误而不一致。
    """The label file and horizon ``05_evaluation`` actually uses.

    05 used to hardcode both, and this helper read the two literals so the
    equivalence check below ran on the notebook's values rather than the
    configured ones. It no longer hardcodes them: it takes the label from
    ``setup.yaml`` and the horizon from ``resolve_label_buffer``, so there is one
    source of truth and a config change moves the notebook with it.

    What has to be checked therefore moves too. The risk was 05 purging on a
    label the case study no longer selects; that is now prevented by
    construction, but only while 05 really does bind both to the config. So this
    asserts the binding structurally and resolves the values the same way the
    notebook does, and the caller keeps its teeth by comparing the
    buffer-derived horizon against the one implied by the label's own name --
    two independent config entries that a typo can still separate.
    """
    tree = ast.parse((REPO_ROOT / "case_studies" / "etfs" / "05_evaluation.py").read_text())

    # 解析语法树，因为只做任意位置的文本匹配，可能匹配到与构造标签表无关的调用。
    bindings: dict[str, ast.expr] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            bindings[target.id] = node.value

    def _calls_named(node: ast.AST, func: str) -> bool:
        return any(
            isinstance(sub, ast.Call)
            and (
                (isinstance(sub.func, ast.Name) and sub.func.id == func)
                or (isinstance(sub.func, ast.Attribute) and sub.func.attr == func)
            )
            for sub in ast.walk(node)
        )

    missing = {"PRIMARY_LABEL", "HAC_MAXLAGS", "LABEL_HORIZON"} - set(bindings)
    assert not missing, (
        "05_evaluation no longer binds "
        f"{sorted(missing)}; read its label and horizon from wherever it now "
        "takes them"
    )

    # 标签须来自 setup.yaml，不能在此重新引入字面值。
    primary_src = ast.dump(bindings["PRIMARY_LABEL"])
    assert "'labels'" in primary_src and "'primary'" in primary_src, (
        "05_evaluation's PRIMARY_LABEL is no longer read from "
        "SETUP['labels']['primary'], so it can now name a label setup.yaml does "
        "not select"
    )
    assert not isinstance(bindings["PRIMARY_LABEL"], ast.Constant), (
        "05_evaluation hardcodes PRIMARY_LABEL again; it must be read from setup.yaml"
    )

    # HAC 带宽也须来自该标签配置的缓冲期。
    assert _calls_named(bindings["HAC_MAXLAGS"], "match") and "LABEL_BUFFER" in {
        sub.id for sub in ast.walk(bindings["HAC_MAXLAGS"]) if isinstance(sub, ast.Name)
    }, (
        "05_evaluation's HAC_MAXLAGS is no longer derived from LABEL_BUFFER, so "
        "the HAC correction and the label can drift apart"
    )
    assert _calls_named(bindings.get("LABEL_BUFFER", ast.Constant(None)), "resolve_label_buffer"), (
        "05_evaluation no longer resolves LABEL_BUFFER through resolve_label_buffer"
    )

    horizon_alias = bindings["LABEL_HORIZON"]
    assert isinstance(horizon_alias, ast.Name) and horizon_alias.id == "HAC_MAXLAGS", (
        "05_evaluation's purge horizon is no longer HAC_MAXLAGS itself, so this "
        "helper would report a horizon the notebook does not use"
    )

    def calls_to(node: ast.AST, method: str) -> list[ast.Call]:
        return [
            sub
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == method
        ]

    def names_in(node: ast.AST) -> set[str]:
        return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}

    # 各条构建标签数据框的语句都必须通过该常量读取；不能只要求它在文件某处出现。
    label_reads = [
        read
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "label_df" for t in node.targets)
        for read in calls_to(node.value, "read_parquet")
    ]
    assert label_reads and all("PRIMARY_LABEL" in names_in(read) for read in label_reads), (
        "05_evaluation must load label_df through PRIMARY_LABEL; a hardcoded "
        "path there would leave the constant, and this check, describing a file "
        "the notebook does not read"
    )

    # 用于清理的标签结束点，必须由该常量的跨度平移得到。
    endpoint_aliases = [
        call
        for call in calls_to(tree, "alias")
        if call.args
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "_label_end"
    ]
    assert endpoint_aliases, "05_evaluation no longer derives a _label_end column"
    for alias in endpoint_aliases:
        assert isinstance(alias.func, ast.Attribute)
        shifts = calls_to(alias.func.value, "shift")
        assert shifts and all("LABEL_HORIZON" in names_in(shift) for shift in shifts), (
            "05_evaluation must shift the calendar by LABEL_HORIZON to derive "
            "_label_end; another horizon there purges a window this check is not "
            "measuring"
        )
    # 经由 05 实际调用的同一函数解析。如果标签规格覆盖 setup.yaml，检查就会和笔记本一起变化。
    #
    # 从 SETUP_YAML 读取设置映射。若使用按环境解析案例目录的 `load_setup_config`，在 CI 的 ML4T_OUTPUT_DIR 下会得到另一文件，曾导致辅助函数抛出 `KeyError: 'labels'`。这里静态核对提交的源码，就应读取提交的配置。
    from utils.artifact_specs import resolve_label_buffer

    setup = yaml.safe_load(SETUP_YAML.read_text())
    primary = str(setup["labels"]["primary"])
    buffer = resolve_label_buffer("etfs", primary, setup)
    assert buffer, f"no label buffer configured for {primary}"
    match = re.match(r"^(\d+)", str(buffer))
    assert match, f"label buffer {buffer!r} does not start with an integer"
    return f"{primary}.parquet", int(match.group(1))


def test_the_two_purges_agree_on_the_shipped_label_panel() -> None:
    # 中文说明
    # 实际执行 ``PER_SYMBOL_ENDPOINT_NOTEBOOKS`` 中针对 05 的豁免所需的等价检查。
    #
    # 05 采用全市场截止日期，若某证券在边界前的标签窗口内有日历缺口，就会清理不足。应直接检查标签面板有无这种证券。未生成标签时跳过；有标签时执行。
    """The 05 exemption in ``PER_SYMBOL_ENDPOINT_NOTEBOOKS``, executed.

    05 uses a market-wide cutoff, which under-purges a symbol whose calendar has
    a gap inside the label window before the boundary. Whether any symbol does is
    a property of the label panel, so check the panel rather than reasoning about
    it. Skips where the labels have not been generated; runs wherever they have.
    """
    pl = pytest.importorskip("polars")
    setup = yaml.safe_load(SETUP_YAML.read_text())
    label_col = setup["labels"]["primary"]
    configured_horizon = int(label_col.rsplit("_", 1)[-1].removesuffix("d"))

    # 在 05 实际读取的数据上运行，并验证它正是 setup.yaml 声明的数据。
    label_file, horizon = evaluation_notebook_label()
    assert (label_file, horizon) == (f"{label_col}.parquet", configured_horizon), (
        f"05_evaluation evaluates {label_file} at horizon {horizon} while "
        f"setup.yaml declares {label_col} at horizon {configured_horizon}. Its "
        "purge is sealing a label the case study no longer selects; update 05 "
        "before relying on the equivalence below."
    )

    artifact = REPO_ROOT / "case_studies" / "etfs" / "labels" / label_file
    if not artifact.exists():
        pytest.skip(f"{artifact.relative_to(REPO_ROOT)} not generated locally")

    label_df = pl.read_parquet(artifact).select(["timestamp", "symbol"])
    holdout_start = date.fromisoformat(setup["evaluation"]["holdout_start"])

    market_wide = _kept_market_wide(label_df, horizon, holdout_start)
    per_symbol = _kept_per_symbol(label_df, horizon, holdout_start)

    under_purged = sorted(market_wide - per_symbol)[:5]
    assert market_wide == per_symbol, (
        f"05_evaluation's market-wide cutoff and 03's per-symbol purge no longer "
        f"keep the same rows on {label_col}: "
        f"{len(market_wide - per_symbol)} rows kept only by the market-wide "
        f"cutoff (e.g. {under_purged}), {len(per_symbol - market_wide)} only by "
        "the per-symbol purge. The exemption of 05_evaluation.py from "
        "PER_SYMBOL_ENDPOINT_NOTEBOOKS rested on that equivalence, so convert 05 "
        "to the per-symbol form -- derive _label_end with "
        '.shift(-LABEL_HORIZON).over("symbol") as 02 and 03 do.'
    )


def test_the_label_and_horizon_are_resolved_from_the_configured_primary_label() -> None:
    # 中文说明
    # 标签及跨度都应从同一次配置读取中取得，不采用字面量。
    #
    # 硬编码 21 只在 ``labels.primary`` 不变时正确；一旦主标签改变，所有依赖决策周期的窗口都会静默出错。
    """The label and its horizon come from one config read, never from a literal.

    A hardcoded 21 works until ``labels.primary`` changes, and then every window
    that depends on the decision cycle is silently wrong for the label in force.
    """
    source = (REPO_ROOT / "case_studies" / "etfs" / "03_financial_features.py").read_text()

    assert 'setup["labels"]["primary"]' in source, (
        "03_financial_features must take the label column from setup.yaml "
        "labels.primary, not from a filename literal"
    )
    hardcoded = re.search(r"^LABEL_HORIZON\s*=\s*\d+", source, re.MULTILINE)
    assert hardcoded is None, (
        f"03_financial_features hardcodes the label horizon ({hardcoded.group(0) if hardcoded else ''}). "
        "Derive it from the configured primary label instead."
    )
    assert re.search(r'read_parquet\([^)]*"fwd_ret_\d+d\.parquet"', source) is None, (
        "03_financial_features names a label file literally; read the configured "
        "primary label's parquet instead"
    )
    # 这里原有两条断言，要求解析的跨度传入结束点清理及 Newey–West 滞后。它们都属于阶段 03 的 IC 筛查；``rules/stages/03-financial-features.md`` 已移除该筛查。跨度仍从配置的标签读取，但当前只有持续性图使用，因为该图至少要观察一个决策周期。
    assert "resolve_label_horizon(" in source, (
        "the decision cycle must be resolved from the configured primary label"
    )


def test_the_narrative_states_the_configured_horizon() -> None:
    # 中文说明
    # 正文以天数描述跨度，必须与配置一致，避免解释一个标签却实际计算另一个标签。
    """The prose names a horizon in days; it has to be the configured one, or the
    notebook explains one label while computing another."""
    setup = yaml.safe_load(SETUP_YAML.read_text())
    horizon = int(setup["labels"]["primary"].rsplit("_", 1)[-1].removesuffix("d"))
    source = (REPO_ROOT / "case_studies" / "etfs" / "03_financial_features.py").read_text()

    stated = {int(n) for n in re.findall(r"(\d+)-day (?:forward|label|return)", source)}
    assert stated <= {horizon}, (
        f"03_financial_features describes {sorted(stated - {horizon})}-day labels "
        f"while setup.yaml configures a {horizon}-day horizon "
        f"({setup['labels']['primary']})"
    )


def _point_case_study_dir_at(monkeypatch, case_dir) -> None:
    # 中文说明
    # 让合成案例的所有 setup.yaml 读取都指向 ``case_dir``。
    #
    # ``append_holdout_fold_if_needed`` 经 ``build_holdout_cv`` 推导边界，后者自行读取留出窗口和标签缓冲，确保只有一套推导来源。两种读取都经 ``get_case_study_dir`` 解析并缓存，因此若测试只替换其中一个读取器，或忘记处理缓存，就会暗中测到另一个案例。
    """Route every setup.yaml read for a synthetic case study at ``case_dir``.

    ``append_holdout_fold_if_needed`` derives its boundaries through
    ``build_holdout_cv``, which reads the holdout window and the label buffers itself
    rather than taking them from the caller - that is what makes it the one derivation.
    Both readers resolve through ``get_case_study_dir`` and both memoize, so a test that
    patches one of them or forgets the caches silently measures a different case study.
    """
    import case_studies.utils.cv_window as cv_window
    import utils.artifact_specs as artifact_specs
    import utils.modeling as modeling

    for module in (modeling, artifact_specs, cv_window):
        monkeypatch.setattr(module, "get_case_study_dir", lambda *_a, **_k: case_dir)
    artifact_specs._load_setup_config_cached.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    cv_window._holdout_window.cache_clear()
    monkeypatch.setattr(artifact_specs, "load_label_spec", lambda *_a, **_k: None, raising=False)


def test_the_holdout_fold_trains_on_everything_before_the_seal(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 对封存留出期评估时只做一次重新训练，训练窗口必须纳入封存前所有可用历史。
    #
    # ``generate_cv_splits`` 从留出边界向后回推：第 0 折离现在最近，训练起点也最晚，清单顺序从新到旧。``append_holdout_fold_if_needed`` 曾使用 ``splits[0]["train_start"]``，取到最短的训练窗口。对 etfs 而言它从 2008-01-02 才开始，真正最早的折始于 2005-01-03，因此留出重训静默损失三年数据，而且只有留出路径会遇到。
    """The holdout retrain is the one fit the sealed holdout ever sees, so the window it
    trains on has to be everything available before the seal.

    ``generate_cv_splits`` steps backward from the holdout boundary: fold 0 is the most
    recent fold and carries the *latest* training start, and the list runs newest to
    oldest. ``append_holdout_fold_if_needed`` took ``splits[0]["train_start"]``, which is
    the shortest window of the set, not the longest. On etfs that is 2008-01-02 against an
    earliest fold start of 2005-01-03 - three years dropped from the retrain, silently,
    and only on the holdout path where nothing else would show it.
    """
    import pandas as pd
    import polars as pl

    from utils.modeling import ModelingDataset, append_holdout_fold_if_needed

    case_dir = tmp_path / "cs"
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "config" / "setup.yaml").write_text(
        yaml.safe_dump(
            {
                "evaluation": {"holdout_start": "2018-01-02", "holdout_end": "2018-12-31"},
                "labels": {"primary": "fwd_ret_5d", "buffer": "5D"},
            }
        )
    )
    _point_case_study_dir_at(monkeypatch, case_dir)

    sessions = pd.bdate_range("2005-01-03", "2018-12-31")
    # 依 generate_cv_splits 输出顺序，最近的折在前。
    splits = [
        {
            "fold": i,
            "train_start": pd.Timestamp(f"{2008 - i}-01-02"),
            "train_end": pd.Timestamp(f"{2017 - i}-11-29"),
            "val_start": pd.Timestamp(f"{2017 - i}-12-29"),
            "val_end": pd.Timestamp(f"{2018 - i}-11-29"),
        }
        for i in range(3)
    ]
    mds = ModelingDataset.__new__(ModelingDataset)
    mds.splits = splits
    mds.date_col = "timestamp"
    mds.dataset = pl.DataFrame({"timestamp": list(sessions)})
    mds._input_lineage = object()

    append_holdout_fold_if_needed(mds, "holdout", "whatever")

    holdout = mds.splits[-1]
    assert holdout["fold"] == 3
    assert holdout["train_start"] == pd.Timestamp("2006-01-02"), (
        "the holdout fold must start at the earliest train_start across folds, "
        f"not splits[0]'s {splits[0]['train_start']}"
    )
    # 不能使用 `holdout_start`。训练应在边界前按面板自身交易网格留出一个已声明缓冲，正是 `build_holdout_cv` 推导的结果。旧函数同时犯了两个错误：最后训练标签的结果延伸进留出期，而且训练掩码两端都包含，边界交易日被同一折同时用于训练和评分。
    excluded = [d for d in sessions if holdout["train_end"] < d < holdout["val_start"]]
    assert len(excluded) == 5, "a 5D buffer seals five sessions, not zero"
    assert holdout["train_end"] < holdout["val_start"] == pd.Timestamp("2018-01-02")
    assert mds._input_lineage is None, "the memoized lineage describes the pre-append fold set"


def test_the_holdout_fold_covers_every_bar_of_the_final_configured_session(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 将上界定在零点会使日内面板失去整个末交易日。
    #
    # ``holdout_end`` 的配置是一个日期，解析后为当日零点，而所有折均使用 ``timestamp <= val_end`` 过滤。对分钟柱，最后一整个交易日均在该上界之后，虽写出却从未评分。nasdaq100_microstructure 的实测表明，在 ``04_model_based_features`` 修复生产端后，留出折从 19,800,687 行增至 19,839,297 行，但消费端仍读不到新增行。
    """An intraday panel loses its whole last session to a midnight upper bound.

    ``holdout_end`` is configured as a date. Parsed it is that date at midnight,
    and every fold filter here is ``timestamp <= val_end``, so on minute bars the
    entire final session sorts after the bound and is written but never scored.
    Measured on nasdaq100_microstructure: the producer side was fixed in
    ``04_model_based_features`` and the holdout fold went 19,800,687 to 19,839,297
    rows, none of which the consumer could read.
    """
    import pandas as pd
    import polars as pl

    from utils.modeling import ModelingDataset, append_holdout_fold_if_needed

    case_dir = tmp_path / "cs"
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "config" / "setup.yaml").write_text(
        yaml.safe_dump(
            {
                "evaluation": {"holdout_start": "2021-01-04", "holdout_end": "2021-12-31"},
                "labels": {"primary": "fwd_ret_60m", "buffer": "60min"},
            }
        )
    )
    _point_case_study_dir_at(monkeypatch, case_dir)

    mds = ModelingDataset.__new__(ModelingDataset)
    mds.splits = [
        {
            "fold": 0,
            "train_start": pd.Timestamp("2020-01-02 09:30"),
            "train_end": pd.Timestamp("2020-12-30 15:58"),
            "val_start": pd.Timestamp("2020-12-31 09:32"),
            "val_end": pd.Timestamp("2020-12-31 15:58"),
        }
    ]
    mds.date_col = "timestamp"
    mds.dataset = pl.DataFrame(
        {"timestamp": list(pd.date_range("2020-01-02 09:32", "2021-12-31 15:58", freq="30min"))}
    )
    mds._input_lineage = object()

    append_holdout_fold_if_needed(mds, "holdout", "whatever")
    holdout = mds.splits[-1]

    # 构造配置末日中用于决策的分钟时间戳，如日内面板中的实际形态，没有一个位于零点。
    final_session = pd.date_range("2021-12-31 09:32", "2021-12-31 15:58", freq="2min")
    in_window = (final_session >= holdout["val_start"]) & (final_session <= holdout["val_end"])
    assert in_window.all(), (
        f"{(~in_window).sum()} of {len(final_session)} bars of the final configured "
        f"session fall outside [{holdout['val_start']}, {holdout['val_end']}]"
    )
    # 同时核对确实到此为止：配置末日之后的交易日必须排除。
    next_session = pd.Timestamp("2022-01-03 09:32")
    assert next_session > holdout["val_end"]


def test_a_holdout_end_naming_an_instant_is_taken_literally() -> None:
    # 中文说明
    # 配置若明确写出日内时间，就按该时点处理。
    """A config that names a time of day means that time, not the end of the day."""
    import pandas as pd

    from utils.modeling import _inclusive_end_of

    assert _inclusive_end_of("2021-12-31 15:58") == pd.Timestamp("2021-12-31 15:58")
    assert _inclusive_end_of("2021-12-31") > pd.Timestamp("2021-12-31 23:59:59")
    assert _inclusive_end_of("2021-12-31") < pd.Timestamp("2022-01-01")

    # 显式指定午夜零点代表一个时点，而非整日。它解析出的 Timestamp 与裸日期相同，故须根据原配置字符串判定。
    assert _inclusive_end_of("2021-12-31 00:00:00") == pd.Timestamp("2021-12-31")


# 另一种封存机制。上述 ``PER_SYMBOL_ENDPOINT_NOTEBOOKS`` 从源码检查是否基于移位后的标签结束点清理。阶段 03 不采用清理，而仅用留出期前的行重新构建全特征面板，再要求所有输出列在与完整构建共有的行上数值一致（``case_studies/utils/feature_engineering.py::assert_values_agree``）。它能同时捕获跨样本拟合的缩尾边界、标准化器或编码器，无需逐个特征手工标记。
#
# 这种封存比源码模式更强，原先通过*执行*笔记本验证，却没有静态断言确认该机制仍存在。因此以后若删除，所有静态检查都可能继续通过，正如本文件文档记录的 2026-07-21 回退。这里为其单列清单。九本阶段 03 笔记本中八本使用此机制。``us_equities_panel/03_financial_features`` 有自己的上方测试（``test_us_equities_panel_03_restricts_the_evaluation_on_the_label_endpoint``）；它从开发行估缩尾边界，无第二次构建可供比较，故不列入。
RECONSTRUCTION_SEALED_NOTEBOOKS = [
    "case_studies/cme_futures/03_financial_features.py",
    "case_studies/crypto_perps_funding/03_financial_features.py",
    "case_studies/etfs/03_financial_features.py",
    "case_studies/fx_pairs/03_financial_features.py",
    "case_studies/nasdaq100_microstructure/03_financial_features.py",
    "case_studies/sp500_equity_option_analytics/03_financial_features.py",
    "case_studies/sp500_options/03_financial_features.py",
    "case_studies/us_firm_characteristics/03_financial_features.py",
]


def _module_level_bindings(tree: ast.Module) -> dict[str, ast.expr]:
    # 中文说明
    # 按名称收集所有仅在模块级赋值一次的 ``name = expr``。
    """Every ``name = expr`` assigned once at module scope, by name."""
    bindings: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bindings[target.id] = node.value
    return bindings


def _expanded_source(node: ast.expr, bindings: dict[str, ast.expr], source: str) -> str:
    # 中文说明
    # 展开三层模块级名称引用后得到的节点源码。
    #
    # 笔记本可以为边界过滤器（``_before``）、经过限制的数据框（``pre_holdout``）或两者命名，所以调用本身未必直接写有边界。追踪这些绑定，使一次检查可覆盖八本笔记本。
    """The node's source with module-level names substituted, three levels deep.

    A notebook may name the boundary filter (``_before``), the restricted frame
    (``pre_holdout``) or both, so the boundary is not always spelled inside the
    call itself. Following the binding is what lets one check cover all eight
    rather than eight regexes.
    """
    text = ast.get_source_segment(source, node) or ""
    for _ in range(3):
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        expansion = [
            ast.get_source_segment(source, bindings[name]) or ""
            for name in sorted(names)
            if name in bindings
        ]
        if not expansion:
            break
        text = text + "\n" + "\n".join(expansion)
        node = ast.parse("(" + ", ".join(f"({e})" for e in expansion) + ",)").body[0].value
    return text


@pytest.mark.parametrize("rel_path", RECONSTRUCTION_SEALED_NOTEBOOKS)
def test_stage_03_is_sealed_by_reconstruction(rel_path: str) -> None:
    # 中文说明
    # 阶段 03 须在不使用留出期的条件下重建面板，并比较每一个输出列。
    #
    # 四项条件要同时满足，任取其一都可能被无效检查蒙混过去：确实发起调用；第二个数据框由重新构建生成；两个框都止于边界；比较覆盖实际输出特征列，而非人为挑的几个。
    """Stage 03 rebuilds the panel without the holdout and compares every column.

    Four things have to hold together, and each of them alone is satisfiable by a
    seal that checks nothing: the call is there, the second frame is *rebuilt*
    rather than sliced out of the first, both frames stop at the boundary, and the
    comparison covers the emitted feature columns rather than a hand-picked few.
    """
    path = REPO_ROOT / rel_path
    source = path.read_text()
    tree = ast.parse(source)
    bindings = _module_level_bindings(tree)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "assert_values_agree"
    ]
    assert calls, (
        f"{rel_path}: no call to assert_values_agree. The holdout seal at this stage is a "
        "rebuild of the panel from the pre-holdout rows compared against the full build; "
        "deleting it leaves every other gate in this file green"
    )
    call = calls[0]
    assert len(call.args) == 2, (
        f"{rel_path}: assert_values_agree takes the full build and the withheld build as "
        f"its two positional arguments; found {len(call.args)}"
    )
    full, withheld = call.args
    keywords = {kw.arg: kw.value for kw in call.keywords}

    # 排除留出期的一侧必须调用构建函数，否则只需将同一面板传两次，自我比较也会通过。
    rebuilt = [
        node
        for node in ast.walk(withheld)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert any(node.func.id.startswith("build") for node in rebuilt), (
        f"{rel_path}: the second argument must rebuild the panel from the pre-holdout rows "
        "(a build_* call); slicing the full build instead compares it against itself"
    )

    for label, side in (("full", full), ("withheld", withheld)):
        expanded = _expanded_source(side, bindings, source)
        assert "HOLDOUT_START" in expanded, (
            f"{rel_path}: the {label} frame passed to assert_values_agree is not restricted "
            "to the rows before HOLDOUT_START, so the comparison does not run on the rows "
            "the two panels share"
        )

    assert "columns" in keywords, f"{rel_path}: assert_values_agree needs columns="
    columns = keywords["columns"]
    assert isinstance(columns, ast.Name), (
        f"{rel_path}: columns= must be the notebook's emitted feature-column list, not a "
        f"literal; a hand-written list seals only the columns someone typed out "
        f"({ast.get_source_segment(source, columns)})"
    )
    assert columns.id in bindings, (
        f"{rel_path}: columns={columns.id} is not assigned at module scope, so what the "
        "seal covers cannot be read from the source"
    )
    assert "keys" in keywords, (
        f"{rel_path}: assert_values_agree needs keys=, the panel key both builds are sorted "
        "on before the values are compared"
    )
