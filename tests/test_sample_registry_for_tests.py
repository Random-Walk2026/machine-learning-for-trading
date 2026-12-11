# 中文说明
# 注册库采样器输出根目录保护机制的测试。
#
# 重新生成流程的第 3 步会先删除每个目标注册库，再打开对应的源注册库。
# 生产环境中的 registry.db 大小为 43-180 MB，且被 Git 忽略。因此，
# --output 一旦设错，就会毁掉保存权威结果的源库，而且无从恢复。
# 这是该流程中唯一无法靠重新运行来挽回的故障。
"""Tests for the registry sampler's output-root guard.

Step 3 of the regeneration path unlinks each destination registry before opening
its source, and a production registry.db is 43-180 MB and gitignored. A wrong
--output therefore destroys the results source of truth with nothing to restore it
from, which is the one failure in this path that cannot be undone by re-running it.
"""

import ast
import sqlite3
from pathlib import Path

from tests.pm_helpers import REPO_ROOT, get_overrides, invocations_for
from tests.sample_registry_for_tests import (
    CASE_STUDY_IDS,
    CODE_CS_DIR,
    DEFAULT_INTERMEDIATES_DIR,
    PINNED_PREDICTION_CONFIGS,
    _populate_sample_db,
    rejected_output_root,
)


def test_the_intended_output_root_is_accepted() -> None:
    assert rejected_output_root(DEFAULT_INTERMEDIATES_DIR) is None


def test_a_case_studies_tree_is_rejected() -> None:
    # 中文说明
    # 规则按目录名判断，而非比较路径是否相等：在工作树中，CODE_CS_DIR 指向工作树自身的目录树，
    # 而正式注册库位于 ~/ml4t/artifacts。
    """Named-directory rule, not path equality: in a worktree CODE_CS_DIR is the
    worktree's own tree while the canonical registries live in ~/ml4t/artifacts."""
    assert rejected_output_root(CODE_CS_DIR) is not None
    assert rejected_output_root(Path.home() / "ml4t" / "code" / "case_studies") is not None
    assert rejected_output_root(CODE_CS_DIR / "etfs") is not None


def test_a_root_resolving_onto_a_source_registry_is_rejected() -> None:
    # 中文说明
    # cs_id 的目标路径是 <root>/<cs_id>/run_log/registry.db，因此，如果根目录位于案例研究目录树的上一级，
    # 即使换个名称，目标路径仍会与源路径重合。
    """The destination for cs_id is <root>/<cs_id>/run_log/registry.db, so a root one
    level above a case-study tree collides with the source even under another name."""
    assert rejected_output_root(CODE_CS_DIR.parent / "case_studies") is not None


def test_a_symlinked_destination_is_rejected(tmp_path: Path) -> None:
    # 中文说明
    # 设置工作树时，会将每个案例研究的 run_log 通过符号链接指向对应的正式目录，
    # 因此，目标目录看似独立、实际却指向同一位置，是常见情况，并不罕见。
    """The worktree setup symlinks each case study's run_log to the canonical one, so
    a destination that only looks separate is the normal case, not an exotic one."""
    root = tmp_path / "intermediates"
    (root / "etfs").mkdir(parents=True)
    (root / "etfs" / "run_log").symlink_to(CODE_CS_DIR / "etfs" / "run_log")

    assert rejected_output_root(root) is not None


def test_a_symlinked_case_study_directory_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "intermediates"
    root.mkdir(parents=True)
    (root / "etfs").symlink_to(CODE_CS_DIR / "etfs")

    assert rejected_output_root(root) is not None


def test_every_case_study_is_covered_by_the_check(tmp_path: Path) -> None:
    # 中文说明
    # 保护机制会遍历 CASE_STUDY_IDS；如果列表为空，检查就形同虚设。
    """The guard iterates CASE_STUDY_IDS; an empty list would make it vacuous."""
    assert len(CASE_STUDY_IDS) == 9
    assert rejected_output_root(tmp_path) is None


# --- 采样注册库中会复制数据行的表 ------------------------------
#
# 第 1 步会复制每张表的 CREATE 语句，因此，即使没有复制某张表的任何数据行，
# 这张表仍会作为空表出现在测试夹具中。随附的九个注册库里，`causal_runs` 和 `backtest_paired_metrics`
# 都是如此：笔记本读取其中任何一张表都找不到数据行，
# 也无法区分“未计算”和“未采样”，
# 因为夹具已经悄然用空表替换了原本有数据的表。


def _source_registry(path: Path) -> sqlite3.Connection:
    # 中文说明
    # 包含两次回测、一次配对比较和一次因果分析运行的注册库。
    """A registry with two backtests, one paired comparison and one causal run."""
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, label TEXT, family TEXT);
        CREATE TABLE prediction_sets (
            prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
        );
        CREATE TABLE backtest_runs (
            backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT
        );
        CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, sharpe REAL);
        CREATE TABLE backtest_fold_metrics (backtest_hash TEXT, fold INTEGER);
        CREATE TABLE backtest_paired_metrics (
            challenger_hash TEXT NOT NULL, benchmark_hash TEXT NOT NULL,
            sharpe_diff REAL, computed_at TEXT NOT NULL,
            PRIMARY KEY (challenger_hash, benchmark_hash)
        );
        CREATE TABLE causal_runs (
            causal_hash TEXT PRIMARY KEY, label TEXT NOT NULL,
            dml_effect REAL, created_at TEXT NOT NULL
        );
        INSERT INTO training_runs VALUES ('t1', 'fwd_ret_5d', 'linear');
        INSERT INTO prediction_sets VALUES ('p1', 't1', 'validation');
        INSERT INTO backtest_runs VALUES ('bt_challenger', 'p1', 'signal');
        INSERT INTO backtest_runs VALUES ('bt_benchmark', 'p1', 'signal');
        INSERT INTO backtest_metrics VALUES ('bt_challenger', 1.4);
        INSERT INTO backtest_metrics VALUES ('bt_benchmark', 0.9);
        INSERT INTO backtest_paired_metrics
            VALUES ('bt_challenger', 'bt_benchmark', 0.5, '2026-01-01');
        INSERT INTO backtest_paired_metrics
            VALUES ('bt_challenger', 'bt_absent', 0.7, '2026-01-01');
        INSERT INTO causal_runs VALUES ('c1', 'fwd_ret_5d', 0.003, '2026-01-01');
        """
    )
    connection.commit()
    return connection


def _sampled(tmp_path: Path) -> sqlite3.Connection:
    src_path, dst_path = tmp_path / "src.db", tmp_path / "dst.db"
    src = _source_registry(src_path)
    dst = sqlite3.connect(dst_path)
    _populate_sample_db(src, dst, dst_path)
    src.close()
    return dst


def test_causal_runs_reaches_the_sampled_registry(tmp_path: Path) -> None:
    # 中文说明
    # 该表以 causal_hash 为键，没有任何筛选条件，因此必须复制全部数据行。
    """Keyed by causal_hash and filtered by nothing, so full is the only answer."""
    dst = _sampled(tmp_path)
    assert dst.execute("SELECT causal_hash FROM causal_runs").fetchall() == [("c1",)]


def test_a_paired_comparison_reaches_it_when_both_sides_do(tmp_path: Path) -> None:
    dst = _sampled(tmp_path)
    pairs = dst.execute(
        "SELECT challenger_hash, benchmark_hash FROM backtest_paired_metrics"
    ).fetchall()
    assert ("bt_challenger", "bt_benchmark") in pairs


def test_a_pair_whose_benchmark_was_not_sampled_is_dropped(tmp_path: Path) -> None:
    # 中文说明
    # benchmark_hash 没有外键约束，因此没有其他机制会剔除这条记录，
    # 而以夹具中不存在的回测为基准的比较也无法解读。
    """benchmark_hash carries no foreign key, so nothing else would drop it, and a
    comparison against a backtest the fixture does not have is not readable."""
    dst = _sampled(tmp_path)
    benchmarks = {
        row[0] for row in dst.execute("SELECT benchmark_hash FROM backtest_paired_metrics")
    }
    assert "bt_absent" not in benchmarks


def test_a_registry_without_these_tables_still_samples(tmp_path: Path) -> None:
    # 中文说明
    # 占位注册库或较旧的正式注册库可能两张表都没有，这不算错误。
    """A stub or an older canonical registry has neither, and that is not an error."""
    src_path, dst_path = tmp_path / "src.db", tmp_path / "dst.db"
    src = sqlite3.connect(src_path)
    src.executescript(
        """
        CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, label TEXT, family TEXT);
        CREATE TABLE prediction_sets (
            prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
        );
        CREATE TABLE backtest_runs (
            backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT
        );
        CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, sharpe REAL);
        CREATE TABLE backtest_fold_metrics (backtest_hash TEXT, fold INTEGER);
        INSERT INTO training_runs VALUES ('t1', 'fwd_ret_5d', 'linear');
        """
    )
    src.commit()
    dst = sqlite3.connect(dst_path)

    stats = _populate_sample_db(src, dst, dst_path)

    assert stats["causal_runs"] == 0
    assert stats["status"] == "OK"


PARAMETERS_CELL = '# %% tags=["parameters"]'


def _parameters_cell(notebook_py: Path) -> str | None:
    # 中文说明
    # 如果百分号格式的笔记本声明了参数单元格，则返回该单元格的源码。
    #
    # Papermill 只替换该单元格中的赋值，因此，在笔记本后面定义的 ``*_CONFIG``
    # 不是参数，不能当作参数读取。
    # 该单元格从带标签的标记开始，到下一处位于行首的 ``# %%`` 为止。
    """The source of a percent-format notebook's parameters cell, if it declares one.

    Papermill replaces assignments in that cell and nowhere else, so a ``*_CONFIG``
    defined further down the notebook is not a parameter and must not be read as one.
    The cell runs from the tagged marker to the next ``# %%`` at the start of a line.
    """
    lines = notebook_py.read_text(encoding="utf-8").splitlines()
    try:
        opened = lines.index(PARAMETERS_CELL)
    except ValueError:
        return None
    body = lines[opened + 1 :]
    for offset, line in enumerate(body):
        if line.startswith("# %%"):
            return "\n".join(body[:offset])
    return "\n".join(body)


def _pinned_parameters_of(notebook_py: Path) -> tuple[str | None, dict[str, str]]:
    # 中文说明
    # 笔记本的 CASE_STUDY_ID，以及其参数单元格中获赋值的 ``*_CONFIG`` 名称。
    #
    # 两者的值都从该单元格的赋值语句中按字符串常量读取，
    # 这正是 papermill 在运行时替换的内容。
    """A notebook's CASE_STUDY_ID and the ``*_CONFIG`` names its parameters cell assigns.

    Both are read as string constants assigned in that cell, which is what papermill
    replaces at run time.
    """
    cell = _parameters_cell(notebook_py)
    if cell is None:
        return None, {}
    case_study_id: str | None = None
    configs: dict[str, str] = {}
    for node in ast.parse(cell).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        value = node.value
        if not isinstance(target, ast.Name):
            continue
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        if target.id == "CASE_STUDY_ID":
            case_study_id = value.value
        elif target.id.endswith("_CONFIG"):
            configs[target.id] = value.value
    return case_study_id, configs


def test_every_config_a_pinned_notebook_runs_with_is_declared_for_sampling() -> None:
    # 中文说明
    # 采样器遗漏某项配置时，故障只会在 CI 中出现，而且要到运行中途才会暴露。
    #
    # PINNED_PREDICTION_CONFIGS 决定将哪些配置的预测 Parquet 文件放入
    # 夹具。没有机制将这份声明与笔记本实际请求的配置关联起来：_resolve_pinned_hashes
    # 对照生产环境检查声明，而生产环境中所有配置都存在。因此，即使某个名称被声明遗漏，
    # 仍能查到对应的注册库记录，但记录没有对应的产物，笔记本便会在运行中途
    # 抛出异常。这种情况已经发生过一次，出问题的是
    # 26_mlops_governance/02_online_drift_detection。
    #
    # 测试会检查配置名称的两个来源：笔记本自身参数单元格中的 ``*_CONFIG`` 默认值，
    # 以及 `tests/overrides.yaml` 指定的替换值。即使某个默认值当前已被覆盖，
    # 也要检查，因为声明本应包含该默认配置。这样，一旦重新生成的夹具包含
    # 所有固定配置，就可以删除覆盖项。测试通过
    # ``invocations_for`` 枚举各次运行，而不直接读取 ``parameters``，因此，即使某个条目改用
    # ``invocations`` 结构，仍会接受验证，不会被悄然跳过。被跳过的条目
    # 看起来与通过验证的条目完全一样。
    """A configuration the sampler does not carry fails only in CI, halfway through a run.

    PINNED_PREDICTION_CONFIGS is what puts a configuration's predictions parquet in the
    fixture. Nothing couples it to what the notebooks actually ask for: _resolve_pinned_hashes
    checks the declaration against production, where every configuration exists, so a name
    the declaration omits resolves a registry row with no artifact behind it and the notebook
    raises mid-run. That has happened once already, to
    26_mlops_governance/02_online_drift_detection.

    Both sources of a name are checked: the ``*_CONFIG`` defaults in the notebook's own
    parameters cell, and whatever `tests/overrides.yaml` replaces them with. A default is
    checked even where an override currently replaces it, because the declaration is meant
    to carry it - that is what lets an override be deleted once a regenerated fixture holds
    every pinned configuration. Runs are enumerated through
    ``invocations_for`` rather than by reading ``parameters``, so an entry moved to the
    ``invocations`` shape is validated rather than silently dropped - and a dropped entry
    looks exactly like a passing one.
    """
    checked: list[str] = []
    for notebook_py in sorted(REPO_ROOT.rglob("*.py")):
        if any(part.startswith(".") for part in notebook_py.parts):
            continue
        text = notebook_py.read_text(encoding="utf-8")
        if "CASE_STUDY_ID" not in text:
            continue
        case_study_id, defaults = _pinned_parameters_of(notebook_py)
        declared = PINNED_PREDICTION_CONFIGS.get(case_study_id or "")
        if not declared:
            continue

        key = notebook_py.relative_to(REPO_ROOT).with_suffix("").as_posix()
        names = {config for _family, _label, config, _split in declared}
        for run in invocations_for(get_overrides(key), key=key):
            named = set(defaults.items()) | {
                (name, value)
                for name, value in run.parameters.items()
                if name.endswith("_CONFIG") and isinstance(value, str)
            }
            if not named:
                continue
            where = f"{key} [{run.id}]" if run.id else key
            missing = {f"{name}={value}" for name, value in named if value not in names}
            assert not missing, (
                f"{where} names a configuration the fixture is not built to carry: "
                f"{sorted(missing)}. Add it to PINNED_PREDICTION_CONFIGS[{case_study_id!r}] "
                "in tests/sample_registry_for_tests.py, or name one already there."
            )
            checked.append(where)

    assert checked, (
        "no notebook names a *_CONFIG for a case study in PINNED_PREDICTION_CONFIGS, "
        "so this check covered nothing"
    )
