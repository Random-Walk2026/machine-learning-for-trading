# 中文说明
# case_studies/utils/analytics.py 的测试——注册库查询契约。
#
# 依照记忆规则 ``feedback_results_json``：“只查注册库，绝不读取 JSON 文件。”
# 第 6–20 章的分析笔记本统一通过本模块获取
# IC / AUC / 夏普比率的数值，供书中使用。这些查询中只要有一个悄然发生功能退化，
# 所有跨章节汇总表就都会出错。
#
# 测试从三个层面锁定预期行为：
#
# 1. **元数据不变量**——用于声明 9 个案例研究 ID 的几个字典
#    必须具有相同的键，以免只在一个字典中添加新案例，
#    却在另一个字典中漏掉它。
#
# 2. **路径解析**——``_cs_dir`` / ``registry_path`` 遵循
#    ``ML4T_OUTPUT_DIR`` 的设置，以实现测试隔离。
#
# 3. **查询契约**——使用预先填入测试数据的 SQLite 注册库进行验证：
#    - ``load_model_ic`` 按 family、split 和 case_studies 列表筛选，
#      返回预期的数据行，并附带 ``case_study`` 标签列。
#    - ``load_classification_metrics`` 要求 ``task_type = 'classification'``。
#    - ``load_best_ic_per_family`` 为每个 (case_study, family) 组合
#      选取最大的 IC，也可以限定只考虑主标签。
#    - ``load_chapter_backtests("ch16")`` 映射到 ``stage="signal"``，并
#      连接 backtest_runs × backtest_metrics × prediction_sets ×
#      training_runs。
#    - 规格辅助函数：``extract_cost_bps`` 从 v1 或 v2 回测规格中读取佣金和滑点
#      并求和；``extract_allocator`` 读取
#      strategy.allocation.method。
"""Tests for case_studies/utils/analytics.py — registry query contracts.

Per memory rule ``feedback_results_json``: "Registry only, never JSONs."
This module is the canonical path Ch6–Ch20 insights notebooks take to pull
IC / AUC / Sharpe numbers into the book. A silent regression in any of
these queries would corrupt every cross-chapter summary table.

The tests pin three layers:

1. **Metadata invariants** — the handful of dicts that declare the 9
   case-study IDs must agree on keys, so a new case study can't be added
   to one dict and forgotten in another.

2. **Path resolution** — ``_cs_dir`` / ``registry_path`` honor
   ``ML4T_OUTPUT_DIR`` for test isolation.

3. **Query contracts** — against a seeded SQLite registry:
   - ``load_model_ic`` filters by family, split, case_studies list and
     returns the expected rows with a ``case_study`` label column.
   - ``load_classification_metrics`` requires ``task_type = 'classification'``.
   - ``load_best_ic_per_family`` picks max IC per (case_study, family)
     pair and optionally restricts to the primary label.
   - ``load_chapter_backtests("ch16")`` maps to ``stage="signal"`` and
     joins backtest_runs × backtest_metrics × prediction_sets ×
     training_runs.
   - Spec helpers: ``extract_cost_bps`` sums commission + slippage
     from either v1 or v2 backtest specs; ``extract_allocator`` reads
     strategy.allocation.method.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils import analytics

# -----------------------------------------------------------------------------
# 元数据不变量
# -----------------------------------------------------------------------------


class _StudyStub:
    # 中文说明
    # 仅提供 `superseded_members` 会访问的属性。
    #
    # 真正的 Study 需要磁盘上有已发布的案例目录。这里的血缘查询无论如何都没有数据可读，
    # 而无数据可读正是要测试的情形。
    """The attributes `superseded_members` reaches for, and nothing else.

    A real Study needs a released case directory on disk; the lineage query here has
    nothing to read either way, and reading nothing is the condition under test.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.release_case_root = Path(root)
        self.read_only = True


def test_case_study_ids_match_metadata_keys() -> None:
    assert list(analytics.CASE_STUDY_META.keys()) == analytics.CASE_STUDY_IDS


@pytest.mark.parametrize(
    "dict_name",
    ["PRIMARY_LABELS", "SHORT_NAMES", "DATASET_META", "CADENCE_MAP", "DISPLAY_NAMES"],
)
def test_metadata_dict_keys_match_case_study_ids(dict_name) -> None:
    # 中文说明
    # 每个元数据字典都必须列出相同的 9 个案例研究，否则
    # load_best_ic_per_family / load_chapter_backtests 在跨字典连接时会丢失数据行，
    # 而不给出任何提示。
    """Every metadata dict must enumerate the same 9 case studies — otherwise
    cross-dict joins in load_best_ic_per_family / load_chapter_backtests drop
    rows silently.
    """
    d = getattr(analytics, dict_name)
    assert set(d.keys()) == set(analytics.CASE_STUDY_IDS), (
        f"{dict_name} keys differ: missing {set(analytics.CASE_STUDY_IDS) - set(d.keys())}, "
        f"extra {set(d.keys()) - set(analytics.CASE_STUDY_IDS)}"
    )


def test_primary_labels_are_non_empty_strings() -> None:
    for cs, lbl in analytics.PRIMARY_LABELS.items():
        assert isinstance(lbl, str) and lbl, f"{cs}: empty/non-string primary label"


# -----------------------------------------------------------------------------
# 路径解析
# -----------------------------------------------------------------------------


def test_cs_dir_production_path(monkeypatch) -> None:
    # 中文说明
    # 未设置 ML4T_OUTPUT_DIR 时，_cs_dir 回退到 REPO_ROOT/case_studies。
    """With no ML4T_OUTPUT_DIR, _cs_dir falls back to REPO_ROOT/case_studies."""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    from utils.paths import REPO_ROOT

    assert analytics._cs_dir() == REPO_ROOT / "case_studies"


def test_cs_dir_redirects_to_output_dir_when_registry_present(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 已设置 ML4T_OUTPUT_DIR 且 tmp 下存在 registry.db 时，_cs_dir
    # 返回 tmp 根目录，而非生产环境的 case_studies 路径。
    """With ML4T_OUTPUT_DIR set AND a registry.db present under tmp, _cs_dir
    returns the tmp root instead of the production case_studies path.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    (tmp_path / "etfs" / "run_log").mkdir(parents=True)
    (tmp_path / "etfs" / "run_log" / "registry.db").touch()
    assert analytics._cs_dir("etfs") == tmp_path


def test_cs_dir_falls_back_when_registry_missing_under_output_dir(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 已设置 ML4T_OUTPUT_DIR，但其下没有 registry.db → 回退到生产环境路径。
    """ML4T_OUTPUT_DIR set but no registry.db under it → fall back to production."""
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    from utils.paths import REPO_ROOT

    assert analytics._cs_dir("etfs") == REPO_ROOT / "case_studies"


def test_registry_path_is_three_levels_deep(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    (tmp_path / "etfs" / "run_log").mkdir(parents=True)
    (tmp_path / "etfs" / "run_log" / "registry.db").touch()
    p = analytics.registry_path("etfs")
    assert p == tmp_path / "etfs" / "run_log" / "registry.db"


# -----------------------------------------------------------------------------
# 数据库为空或不存在时 _query 的行为
# -----------------------------------------------------------------------------


def test_query_returns_empty_df_when_path_missing(tmp_path) -> None:
    missing = tmp_path / "nope.db"
    out = analytics._query(missing, "SELECT 1")
    assert isinstance(out, pl.DataFrame)
    assert out.is_empty()


def test_query_returns_empty_df_when_no_rows(tmp_path) -> None:
    db = tmp_path / "empty.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.commit()
    conn.close()
    out = analytics._query(db, "SELECT * FROM t")
    assert out.is_empty()


def test_query_returns_populated_df(tmp_path) -> None:
    db = tmp_path / "rows.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE t (x INTEGER, y TEXT)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, "a"), (2, "b")])
    conn.commit()
    conn.close()
    out = analytics._query(db, "SELECT * FROM t ORDER BY x")
    assert out.to_dicts() == [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}]


# -----------------------------------------------------------------------------
# 预填数据的注册库测试夹具：创建模式并填入最少量的数据行
# -----------------------------------------------------------------------------


def _create_registry_schema(conn: sqlite3.Connection) -> None:
    # 中文说明
    # 仅创建注册库模式中分析查询会用到的部分。
    """Create the subset of the registry schema the analytics queries touch."""
    conn.executescript(
        """
        CREATE TABLE training_runs (
            training_hash TEXT PRIMARY KEY,
            family TEXT NOT NULL,
            label TEXT NOT NULL,
            config_name TEXT,
            spec_json TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE prediction_sets (
            prediction_hash TEXT PRIMARY KEY,
            training_hash TEXT NOT NULL,
            checkpoint_value INTEGER,
            checkpoint_kind TEXT,
            split TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE prediction_metrics (
            prediction_hash TEXT PRIMARY KEY,
            computed_at TEXT NOT NULL,
            ic_mean REAL,
            ic_std REAL,
            ic_t REAL,
            n_folds REAL,
            pct_positive REAL,
            task_type TEXT,
            accuracy REAL,
            balanced_accuracy REAL,
            auc_roc REAL,
            auc_pr REAL,
            log_loss REAL,
            brier_score REAL
        );
        CREATE TABLE backtest_runs (
            backtest_hash TEXT PRIMARY KEY,
            prediction_hash TEXT NOT NULL,
            spec_json TEXT,
            stage TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE backtest_metrics (
            backtest_hash TEXT PRIMARY KEY,
            computed_at TEXT NOT NULL,
            sharpe REAL,
            sortino REAL,
            total_return REAL,
            max_drawdown REAL
        );
        CREATE TABLE fold_metrics (
            prediction_hash TEXT NOT NULL,
            fold_id INTEGER NOT NULL,
            computed_at TEXT NOT NULL,
            ic REAL,
            PRIMARY KEY (prediction_hash, fold_id)
        );
        """
    )


def _seed_registry(db_path: Path) -> None:
    # 中文说明
    # 向注册库填入 4 次训练运行、相应的预测以及 2 次回测的记录。
    #
    # 数据布局（etfs）：
    #     linear_a / fwd_ret_21d / 验证集 / ic=0.05 / 回归
    #     linear_b / fwd_ret_21d / 验证集 / ic=0.08 / 回归  <- 最佳线性模型
    #     gbm_a / fwd_ret_21d / 验证集 / ic=0.10 / 回归  <- 最佳 gbm（主标签）
    #     gbm_a / fwd_ret_21d / 留出集 / ic=0.03 / 回归
    #     linear_c / fwd_dir_5d / 验证集 / ic=0.04 / 分类 (task_type='classification')
    # 另有 1 次 ch16（信号）回测和 1 次 ch17（配置）回测，两者使用
    # 相同的 gbm prediction_hash。
    """Populate a registry with 4 training runs + predictions + 2 backtests.

    Layout (etfs):
        linear_a / fwd_ret_21d / validation / ic=0.05 / regression
        linear_b / fwd_ret_21d / validation / ic=0.08 / regression  <- best linear
        gbm_a / fwd_ret_21d / validation / ic=0.10 / regression  <- best gbm (primary)
        gbm_a / fwd_ret_21d / holdout / ic=0.03 / regression
        linear_c / fwd_dir_5d / validation / ic=0.04 / classification (task_type='classification')
    Plus 1 ch16 (signal) backtest and 1 ch17 (allocation) backtest on the
    same gbm prediction_hash.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    _create_registry_schema(conn)

    # training_runs
    conn.executemany(
        "INSERT INTO training_runs VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("th_lin_a", "linear", "fwd_ret_21d", "ridge_a100", None, "2024-01-01T00:00:00"),
            ("th_lin_b", "linear", "fwd_ret_21d", "ridge_b100", None, "2024-01-01T00:00:00"),
            ("th_gbm_a", "gbm", "fwd_ret_21d", "default", None, "2024-01-01T00:00:00"),
            ("th_lin_c", "linear", "fwd_dir_5d", "logistic", None, "2024-01-01T00:00:00"),
        ],
    )
    # prediction_sets
    conn.executemany(
        "INSERT INTO prediction_sets VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("ph_lin_a_val", "th_lin_a", 0, "final", "validation", "2024-01-02T00:00:00"),
            ("ph_lin_b_val", "th_lin_b", 0, "final", "validation", "2024-01-02T00:00:00"),
            ("ph_gbm_a_val", "th_gbm_a", 100, "final", "validation", "2024-01-02T00:00:00"),
            ("ph_gbm_a_hol", "th_gbm_a", 100, "final", "holdout", "2024-01-02T00:00:00"),
            ("ph_lin_c_val", "th_lin_c", 0, "final", "validation", "2024-01-02T00:00:00"),
        ],
    )
    # prediction_metrics——回归与分类
    conn.executemany(
        "INSERT INTO prediction_metrics (prediction_hash, computed_at, ic_mean, task_type, "
        "auc_roc, accuracy) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("ph_lin_a_val", "2024-01-03", 0.05, "regression", None, None),
            ("ph_lin_b_val", "2024-01-03", 0.08, "regression", None, None),
            ("ph_gbm_a_val", "2024-01-03", 0.10, "regression", None, None),
            ("ph_gbm_a_hol", "2024-01-03", 0.03, "regression", None, None),
            ("ph_lin_c_val", "2024-01-03", 0.04, "classification", 0.62, 0.55),
        ],
    )
    # backtest_runs——基于 gbm 预测的一次信号回测（ch16）和一次配置回测（ch17）
    spec_v2 = {
        "version": 2,
        "strategy": {"allocation": {"method": "inverse_vol"}},
        "backtest_config": {
            "commission": {"rate": 0.0005},  # 5 个基点
            "slippage": {"rate": 0.0003},  # 3 个基点
        },
    }
    conn.executemany(
        "INSERT INTO backtest_runs VALUES (?, ?, ?, ?, ?)",
        [
            ("bh_sig", "ph_gbm_a_val", json.dumps(spec_v2), "signal", "2024-01-04"),
            ("bh_alloc", "ph_gbm_a_val", json.dumps(spec_v2), "allocation", "2024-01-04"),
        ],
    )
    conn.executemany(
        "INSERT INTO backtest_metrics (backtest_hash, computed_at, sharpe, sortino, "
        "total_return, max_drawdown) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("bh_sig", "2024-01-05", 1.2, 1.8, 0.35, -0.10),
            ("bh_alloc", "2024-01-05", 1.5, 2.2, 0.45, -0.08),
        ],
    )
    conn.commit()
    conn.close()


@pytest.fixture
def seeded_registries(tmp_path, monkeypatch) -> Path:
    # 中文说明
    # 在临时输出目录下为 etfs 和 crypto_perps_funding 创建注册库。
    #
    # 第二个案例研究（crypto）的注册库特意留空（仅有模式），
    # 以便跨案例查询在合并时包含一个不贡献任何数据行的分区。
    """Build registries for etfs + crypto_perps_funding under a temp output dir.

    The second case study (crypto) is intentionally empty (only schema) so
    multi-case-study queries have a no-op partition to merge against.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed_registry(tmp_path / "etfs" / "run_log" / "registry.db")

    # crypto：有模式，但没有数据行
    crypto_db = tmp_path / "crypto_perps_funding" / "run_log" / "registry.db"
    crypto_db.parent.mkdir(parents=True)
    conn = sqlite3.connect(str(crypto_db))
    _create_registry_schema(conn)
    conn.commit()
    conn.close()

    return tmp_path


# -----------------------------------------------------------------------------
# load_model_ic
# -----------------------------------------------------------------------------


def _seed_coverage_registry(db_path: Path) -> None:
    # 中文说明
    # 采用当前模式的注册库，其中一个配置的评分覆盖天数较少。
    """A current-shape registry where one config was scored on fewer days."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    _create_registry_schema(conn)
    conn.execute("ALTER TABLE prediction_metrics ADD COLUMN ic_mean_daily REAL")
    conn.execute("ALTER TABLE prediction_metrics ADD COLUMN ic_n_days INTEGER")
    conn.executemany(
        "INSERT INTO training_runs (training_hash, family, config_name, label, spec_json, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("th_short", "gbm", "short_window", "fwd_ret_21d", "{}", "2024-01-01"),
            ("th_full", "gbm", "full_window", "fwd_ret_21d", "{}", "2024-01-01"),
        ],
    )
    conn.executemany(
        "INSERT INTO prediction_sets (prediction_hash, training_hash, checkpoint_value, "
        "checkpoint_kind, split, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("ph_short", "th_short", 0, "final", "validation", "2024-01-02"),
            ("ph_full", "th_full", 0, "final", "validation", "2024-01-02"),
        ],
    )
    conn.executemany(
        "INSERT INTO prediction_metrics (prediction_hash, computed_at, ic_mean, ic_mean_daily, "
        "ic_n_days, task_type) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("ph_short", "2024-01-03", 0.40, 0.40, 40, "regression"),
            ("ph_full", "2024-01-03", 0.10, 0.10, 500, "regression"),
        ],
    )
    conn.commit()
    conn.close()


def test_load_model_ic_drops_partially_covered_prediction_sets(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 短窗口的得分是完整窗口的四倍，两者不具可比性。
    """The short window scores four times higher and is not comparable."""
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed_coverage_registry(tmp_path / "etfs" / "run_log" / "registry.db")

    guarded = analytics.load_model_ic(case_studies=["etfs"], split="validation")
    assert guarded["config_name"].to_list() == ["full_window"]
    assert guarded["coverage_enforced"].to_list() == [True]

    # 如果不检查覆盖范围，只覆盖 40 天的那一行就会排在首位。
    unguarded = analytics.load_model_ic(
        case_studies=["etfs"], split="validation", require_full_coverage=False
    )
    assert unguarded["config_name"].to_list() == ["short_window", "full_window"]
    assert unguarded["coverage_enforced"].to_list() == [False, False]


def test_load_model_ic_does_not_empty_a_registry_mid_backfill(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 该列存在但值全为空：不执行覆盖范围检查，返回数据行，并将标志设为假。
    """The column exists but holds nothing: guard off, rows returned, flag false."""
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    db = tmp_path / "etfs" / "run_log" / "registry.db"
    _seed_coverage_registry(db)
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE prediction_metrics SET ic_n_days = NULL")
    conn.commit()
    conn.close()

    df = analytics.load_model_ic(case_studies=["etfs"], split="validation")

    assert sorted(df["config_name"].to_list()) == ["full_window", "short_window"]
    assert df["coverage_enforced"].unique().to_list() == [False]


def test_load_model_ic_reports_when_a_legacy_registry_cannot_be_guarded(
    seeded_registries,
) -> None:
    # 中文说明
    # 注册库缺少覆盖范围列时，返回的数据行会标记为未执行覆盖范围检查。
    """A registry with no coverage column returns rows flagged as unguarded."""
    df = analytics.load_model_ic(case_studies=["etfs"], split="validation")

    assert df.height > 0
    assert df["coverage_enforced"].unique().to_list() == [False]


def test_load_model_ic_returns_all_families_by_default(seeded_registries) -> None:
    df = analytics.load_model_ic(case_studies=["etfs", "crypto_perps_funding"], split="validation")
    # etfs：验证集中有 3 行（lin_a、lin_b、gbm_a）的 task_type 为回归；
    # lin_c 也属于验证集，但这里的查询不按 task_type 筛选。
    assert df.height == 4
    assert set(df["case_study"].unique().to_list()) == {"etfs"}
    assert set(df["family"].unique().to_list()) == {"linear", "gbm"}


def test_load_model_ic_filters_by_family(seeded_registries) -> None:
    df = analytics.load_model_ic(families="gbm", case_studies=["etfs"], split="validation")
    assert df["family"].unique().to_list() == ["gbm"]
    assert df.height == 1


def test_load_model_ic_filters_by_split_holdout(seeded_registries) -> None:
    df = analytics.load_model_ic(case_studies=["etfs"], split="holdout")
    # 只有 gbm_a 有留出集预测
    assert df.height == 1
    assert df["split"].to_list() == ["holdout"]
    assert df["ic_mean"].to_list() == [0.03]


def test_load_model_ic_returns_empty_when_no_case_study_has_data(seeded_registries) -> None:
    df = analytics.load_model_ic(case_studies=["crypto_perps_funding"], split="validation")
    assert df.is_empty()


def test_load_model_ic_has_case_study_label_column(seeded_registries) -> None:
    df = analytics.load_model_ic(case_studies=["etfs"], split="validation")
    assert "case_study" in df.columns
    assert df["case_study"].unique().to_list() == ["etfs"]


# -----------------------------------------------------------------------------
# load_classification_metrics
# -----------------------------------------------------------------------------


def test_load_classification_metrics_filters_task_type_eq_1(seeded_registries) -> None:
    # 中文说明
    # 应当只返回 linear_c 这一行（task_type='classification'）。
    """Only the linear_c row (task_type='classification') should come back."""
    df = analytics.load_classification_metrics(case_studies=["etfs"], split="validation")
    assert df.height == 1
    assert df["family"].to_list() == ["linear"]
    assert df["auc_roc"].to_list() == [0.62]
    assert df["task_type"].to_list() == ["classification"]


def test_load_classification_metrics_excludes_regression_rows(seeded_registries) -> None:
    # 中文说明
    # 回归数据行（task_type='regression'）不得混入分类视图。
    """Regression rows (task_type='regression') must not leak into the classification view."""
    df = analytics.load_classification_metrics(case_studies=["etfs"], split="validation")
    # 规格要求：不得出现 AUC 为空的数据行
    assert df.filter(pl.col("auc_roc").is_null()).is_empty()


def test_auc_is_the_cross_sectional_value_or_nothing(seeded_registries) -> None:
    # 中文说明
    # 无论一行因何缺少逐日计算的 AUC，`auc` 都不能填入合并样本计算的 AUC。
    #
    # 仅凭该列无法区分这两种原因。每次打开注册库时，`_declare_uncertainty_columns` 都通过 ALTER
    # 添加 `auc_mean_daily` 列，因此在引入该指标前写入的注册库中，这一列存在但值全为空；
    # 在当前注册库中，如果某行对应的横截面样本太少，无法计算均值，
    # 该行也会留空。无论哪种情况，用 `auc_roc` 填补空值，都会把合并样本计算的 AUC
    # 放在标为横截面 AUC 的列中，并将两种指标混在一起排名。
    """`auc` never carries the pooled figure, whichever reason a row has no daily one.

    The two reasons are indistinguishable from the column. `_declare_uncertainty_columns` ALTERs
    `auc_mean_daily` into every registry on open, so a registry written before the metric existed
    has it present and empty; a current registry leaves it null on a row whose cross-section is
    too thin to average. Filling either from `auc_roc` puts the pooled number under a name that
    says cross-sectional and ranks the two against each other.
    """
    db_path = seeded_registries / "etfs" / "run_log" / "registry.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("ALTER TABLE prediction_metrics ADD COLUMN auc_mean_daily REAL")
        conn.commit()

    legacy = analytics.load_classification_metrics(case_studies=["etfs"], split="validation")

    assert legacy.height == 1
    assert legacy["auc"].to_list() == [None]
    assert legacy["auc_roc"].to_list() == [0.62]

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("UPDATE prediction_metrics SET auc_mean_daily = 0.58")
        conn.commit()

    current = analytics.load_classification_metrics(case_studies=["etfs"], split="validation")

    assert current["auc"].to_list() == [0.58]
    assert current["auc_roc"].to_list() == [0.62]


def test_a_legacy_and_a_current_registry_load_together(seeded_registries) -> None:
    # 中文说明
    # 一个注册库没有横截面 AUC，另一个有，两者的查询结果必须能够拼接。
    #
    # 如果一个注册库没有计算横截面 AUC，`auc` 列就全为空，polars 将其读作
    # Null 类型。当另一个注册库返回 Float64 时，跨库拼接会抛出异常，而不会自动
    # 提升列类型。仓库中目前恰有一个注册库处于这种状态，因此使用默认的
    # 案例研究列表就会遇到这个问题。
    """One registry with no cross-sectional AUC and one with it must concatenate.

    `auc` is all-null where a registry computes no cross-sectional AUC, which polars reads back
    as the Null dtype, and the concat across registries raises rather than widening when another
    one returns Float64. A repo registry is in exactly that state today, so the default
    case-study list hit it.
    """
    etfs_db = seeded_registries / "etfs" / "run_log" / "registry.db"
    crypto_db = seeded_registries / "crypto_perps_funding" / "run_log" / "registry.db"
    with sqlite3.connect(str(crypto_db)) as conn:
        conn.execute(
            "INSERT INTO training_runs VALUES (?, ?, ?, ?, ?, ?)",
            ("th_c", "linear", "fwd_dir_5d", "logistic", None, "2024-01-01T00:00:00"),
        )
        conn.execute(
            "INSERT INTO prediction_sets VALUES (?, ?, ?, ?, ?, ?)",
            ("ph_c_val", "th_c", 0, "final", "validation", "2024-01-02T00:00:00"),
        )
        # `ic_mean` 在这里为空，在 etfs 中则有值：如果每个折的横截面 IC
        # 都无定义，分类运行就不会存储横截面 IC，于是第三个列名下也出现了相同的
        # Null 与 Float64 拼接问题。
        conn.execute(
            "INSERT INTO prediction_metrics (prediction_hash, computed_at, ic_mean, task_type, "
            "auc_roc, accuracy) VALUES (?, ?, ?, ?, ?, ?)",
            ("ph_c_val", "2024-01-03", None, "classification", 0.55, 0.51),
        )
        conn.commit()
    # crypto 从未添加过这一列，因此其所有行都没有横截面 AUC。
    with sqlite3.connect(str(etfs_db)) as conn:
        conn.execute("ALTER TABLE prediction_metrics ADD COLUMN auc_mean_daily REAL")
        conn.execute("UPDATE prediction_metrics SET auc_mean_daily = 0.58")
        # 注册库中可能整列为空的不只有 `auc`：`nasdaq100_microstructure` 的多分类
        # 数据行含有 `auc_roc` 和 `accuracy`，而每一行的 `auc_pr`、
        # `log_loss` 和 `brier_score` 都为空，因此同一次拼接在其他列名下也会遇到 Null
        # 与 Float64 类型不一致的问题。
        conn.execute("UPDATE prediction_metrics SET log_loss = 0.61")
        conn.commit()

    # 两种顺序都要测试：将 Null 列拼接到 Float64 列时可以提升类型，反向拼接则不行，因此
    # 只有先读取该列全为空的注册库，才能触发这个错误。
    for order in (
        ["crypto_perps_funding", "etfs"],
        ["etfs", "crypto_perps_funding"],
    ):
        df = analytics.load_classification_metrics(case_studies=order, split="validation")

        assert set(df["case_study"].to_list()) == {"etfs", "crypto_perps_funding"}
        assert df.schema["auc"] == pl.Float64
        assert df.schema["log_loss"] == pl.Float64
        assert df.schema["ic_mean"] == pl.Float64
        by_case = dict(zip(df["case_study"], df["auc"], strict=True))
        assert by_case["etfs"] == 0.58
        assert by_case["crypto_perps_funding"] is None
        by_case_log_loss = dict(zip(df["case_study"], df["log_loss"], strict=True))
        assert by_case_log_loss["etfs"] == 0.61
        assert by_case_log_loss["crypto_perps_funding"] is None
        by_case_ic = dict(zip(df["case_study"], df["ic_mean"], strict=True))
        assert by_case_ic["etfs"] == 0.04
        assert by_case_ic["crypto_perps_funding"] is None


# -----------------------------------------------------------------------------
# load_best_ic_per_family
# -----------------------------------------------------------------------------


def test_load_best_ic_per_family_picks_max_per_pair(seeded_registries) -> None:
    # 中文说明
    # etfs 的主标签是 fwd_ret_21d。在使用该标签的线性模型运行中，
    # lin_b（IC=0.08）优于 lin_a（IC=0.05）。gbm 只有一次运行（IC=0.10）。
    """Primary label for etfs is fwd_ret_21d. Among linear runs on that label,
    lin_b (IC=0.08) beats lin_a (IC=0.05). gbm has only one run (IC=0.10).
    """
    best = analytics.load_best_ic_per_family(case_studies=["etfs"], split="validation")
    rows = {(r["case_study"], r["family"]): r for r in best.to_dicts()}
    assert rows[("etfs", "linear")]["ic_mean"] == 0.08
    assert rows[("etfs", "linear")]["config_name"] == "ridge_b100"
    assert rows[("etfs", "gbm")]["ic_mean"] == 0.10


def test_load_best_ic_per_family_primary_label_excludes_other_labels(
    seeded_registries,
) -> None:
    # 中文说明
    # use_primary_label=True（默认值）时，使用 fwd_dir_5d 标签的 linear_c 运行
    # 不得出现在结果中——仅保留 label == primary 的行。
    """With use_primary_label=True (default), the linear_c run on fwd_dir_5d must
    not appear — only rows with label == primary are kept.
    """
    best = analytics.load_best_ic_per_family(case_studies=["etfs"], split="validation")
    assert all(row["label"] == "fwd_ret_21d" for row in best.to_dicts())


def test_load_best_ic_per_family_use_primary_label_false_includes_all(
    seeded_registries,
) -> None:
    # 中文说明
    # use_primary_label=False 时，fwd_dir_5d 这一行也参与最佳线性模型的评选。
    """With use_primary_label=False, the fwd_dir_5d row competes for best linear."""
    best = analytics.load_best_ic_per_family(
        case_studies=["etfs"], split="validation", use_primary_label=False
    )
    # 线性模型：{lin_a 0.05, lin_b 0.08, lin_c 0.04} 中表现最好的是 lin_b
    linear_row = next(r for r in best.to_dicts() if r["family"] == "linear")
    assert linear_row["ic_mean"] == 0.08


def test_load_best_ic_per_family_adds_display_name(seeded_registries) -> None:
    best = analytics.load_best_ic_per_family(case_studies=["etfs"], split="validation")
    assert "display_name" in best.columns
    assert best["display_name"].unique().to_list() == ["ETFs"]


# -----------------------------------------------------------------------------
# load_chapter_backtests
# -----------------------------------------------------------------------------


def test_load_chapter_backtests_ch16_maps_to_signal_stage(seeded_registries) -> None:
    # 中文说明
    # chapter='ch16' → stage='signal' → 返回 bh_sig 这条回测记录。
    """chapter='ch16' → stage='signal' → returns the bh_sig backtest row."""
    df = analytics.load_chapter_backtests("ch16", case_studies=["etfs"])
    assert df.height == 1
    assert df["backtest_hash"].to_list() == ["bh_sig"]


def test_load_chapter_backtests_explicit_stage_overrides_chapter(seeded_registries) -> None:
    df = analytics.load_chapter_backtests("ch16", stage="allocation", case_studies=["etfs"])
    assert df["backtest_hash"].to_list() == ["bh_alloc"]


def test_load_chapter_backtests_joins_sharpe_and_training_columns(seeded_registries) -> None:
    df = analytics.load_chapter_backtests("ch17", case_studies=["etfs"])
    assert df.height == 1
    row = df.to_dicts()[0]
    assert row["sharpe"] == 1.5
    assert row["family"] == "gbm"
    assert row["config_name"] == "default"


def test_load_chapter_backtests_metrics_filter_selects_columns(seeded_registries) -> None:
    df = analytics.load_chapter_backtests("ch17", case_studies=["etfs"], metrics=["sharpe"])
    # 仅保留元数据列和 sharpe，排除 sortino/total_return/max_drawdown
    assert "sharpe" in df.columns
    assert "sortino" not in df.columns
    assert "total_return" not in df.columns


def test_load_chapter_backtests_returns_empty_for_unused_stage(seeded_registries) -> None:
    df = analytics.load_chapter_backtests("ch18", case_studies=["etfs"])
    assert df.is_empty()


# -----------------------------------------------------------------------------
# 规格辅助函数
# -----------------------------------------------------------------------------


def test_parse_backtest_spec_round_trips_json() -> None:
    spec = {"version": 2, "strategy": {"foo": "bar"}, "backtest_config": {}}
    assert analytics.parse_backtest_spec(json.dumps(spec)) == spec


def test_extract_cost_bps_sums_commission_and_slippage_from_v2_spec() -> None:
    spec_json = json.dumps(
        {
            "version": 2,
            "strategy": {},
            "backtest_config": {
                "commission": {"rate": 0.0005},  # 5 个基点
                "slippage": {"rate": 0.0003},  # 3 个基点
            },
        }
    )
    assert analytics.extract_cost_bps(spec_json) == pytest.approx(8.0)


def test_extract_cost_bps_handles_v1_spec() -> None:
    # 中文说明
    # v1 规格将成本存储在扁平的 ``costs`` 字典中，cost_view 会回退到该字典读取成本。
    """v1 specs store costs in a flat ``costs`` dict; cost_view falls back to it."""
    spec_json = json.dumps({"costs": {"commission_bps": 2.0, "slippage_bps": 1.5}})
    assert analytics.extract_cost_bps(spec_json) == pytest.approx(3.5)


def test_extract_allocator_reads_strategy_allocation_method() -> None:
    spec_json = json.dumps(
        {
            "version": 2,
            "strategy": {"allocation": {"method": "risk_parity"}},
            "backtest_config": {},
        }
    )
    assert analytics.extract_allocator(spec_json) == "risk_parity"


def test_extract_allocator_defaults_to_unknown_when_missing() -> None:
    spec_json = json.dumps({"version": 2, "strategy": {}, "backtest_config": {}})
    assert analytics.extract_allocator(spec_json) == "unknown"


def test_load_model_ic_carries_its_schema_when_nothing_matches(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 空结果保留文档字符串中承诺的列。
    #
    # `pl.DataFrame()` 一列也没有，因此，调用方只要读取某一列——无论是筛选、
    # 选择列，还是检查 `prediction_hash` 是否存在——都会因表结构不符而失败，
    # 无法得知结果为空。2026-09-13 在
    # `etfs/09_dl_lstm` 上观察到了这一情况，当时 `split_retired_members` 拒绝继续处理，提示
    # “候选索引没有 'prediction_hash' 列 ... 它包含的列为 []”，
    # 报告了一个实际并不存在的模式错误。
    #
    # 调用方仍会收到空结果。修正的只是表结构，因此查询出了问题，
    # 仍和以前一样能看出来。
    """An empty result keeps the columns the docstring promises.

    `pl.DataFrame()` has no columns at all, so a caller reading one - a filter, a
    column selection, a guard checking that `prediction_hash` is present - fails on
    the shape instead of seeing that the result is empty. Measured on
    `etfs/09_dl_lstm` 2026-09-13, where `split_retired_members` refused with
    "candidate index has no 'prediction_hash' column ... it carries []" and the
    message described a schema error that was not there.

    The emptiness still reaches the caller. Only the shape is fixed, so a broken
    query is as visible as it was before.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed_coverage_registry(tmp_path / "etfs" / "run_log" / "registry.db")

    empty = analytics.load_model_ic(case_studies=["etfs"], split="holdout")

    assert empty.height == 0
    assert empty.columns == list(analytics.MODEL_IC_SCHEMA)
    assert empty.schema == pl.Schema(analytics.MODEL_IC_SCHEMA)
    # 调用方实际执行的两项操作。
    assert empty["prediction_hash"].to_list() == []
    assert empty.filter(pl.col("family") == "linear").height == 0


def test_load_model_ic_carries_its_schema_when_no_registry_exists(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 完全没有注册库的案例研究也走同一条处理路径。
    """A case study with no registry at all takes the same path."""
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    empty = analytics.load_model_ic(case_studies=["no_such_case_study"], split="validation")

    assert empty.height == 0
    assert empty.columns == list(analytics.MODEL_IC_SCHEMA)


def test_an_empty_candidate_index_splits_instead_of_refusing(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 先前拒绝处理空索引的调用方现在会将其拆分成两个空索引。
    #
    # `split_retired_members` 要求该列存在是合理的——缺少该列时判断哪些成员应退役，
    # 会在没有任何提示的情况下保留所有行。它先前无法区分空结果和结构错误的结果，
    # 因为接收到的这两种结果都没有列。
    """The caller that refused: an empty index now divides into two empty halves.

    `split_retired_members` demands the column, which is right - deciding retirement
    without it would silently keep every row. What it could not do was tell an empty
    result from a mis-shaped one, because both arrive with no columns.
    """
    from case_studies.research.population import split_retired_members

    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed_coverage_registry(tmp_path / "etfs" / "run_log" / "registry.db")
    index = analytics.load_model_ic(case_studies=["etfs"], split="holdout")

    split = split_retired_members(_StudyStub(tmp_path / "etfs"), index)

    assert split.live.height == 0
    assert split.retired.height == 0
    assert "prediction_hash" in split.retired.columns


def test_a_mis_shaped_index_still_refuses_and_says_which(tmp_path) -> None:
    # 中文说明
    # 数据帧有列但缺少所需的那一列时，仍然报错。
    #
    # 这两种情况会分别报告，因此提示信息不会再把
    # 空结果误报为模式错误。
    """A frame that carries columns but not the one asked for is still an error.

    The two cases are reported differently, so the message no longer describes an
    empty result as a schema complaint.
    """
    from case_studies.research.population import split_retired_members

    mis_shaped = pl.DataFrame({"family": ["linear"], "ic_mean": [0.1]})

    with pytest.raises(ValueError, match=r"\['family', 'ic_mean'\]"):
        split_retired_members(_StudyStub(tmp_path), mis_shaped)

    with pytest.raises(ValueError, match="no columns at all"):
        split_retired_members(_StudyStub(tmp_path), pl.DataFrame())
