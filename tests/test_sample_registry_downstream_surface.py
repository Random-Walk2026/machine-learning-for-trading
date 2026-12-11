# 中文说明
# 测试策略分析笔记本所依赖的两个采样步骤。
#
# 之所以需要这两项测试，是因为测试数据即使内部一致，仍可能不满足
# 生产注册表所满足的约定。步骤 3c 保留入选预测的完整成本/风险网格，
# 而按 (family, stage) 分组取前 N 名会跨预测截取网格中的行。
# 产物复制步骤则将各哈希值对应的文件放到位，供后续筛选读取。这两个步骤此前都没有测试覆盖，
# 因此，如果收窄下游查询范围或去掉复制步骤，同一个测试数据缺陷要到下次
# 完整重新生成数据时才会再次暴露。
"""Tests for the two sampling steps a strategy-analysis notebook depends on.

Both exist because a fixture that is internally consistent can still fail a contract
the production registry satisfies. Step 3c keeps a retained prediction's full
cost/risk grid, which top-N-per-(family, stage) slices across predictions; the
artifact copy places the per-hash files selection later reads. Neither had coverage,
so narrowing the downstream query or dropping the copy would resurface the same
fixture defect only at the next full regeneration.
"""

import sqlite3
from pathlib import Path

import pytest

from tests.sample_registry_for_tests import _copy_backtest_artifacts, _populate_sample_db

# 这里声明的是策略分析笔记本为其载体规划的完整风险网格。
RISK_GRID = 14
COST_GRID = 5
# 该值大于 TOP_N_PER_GROUP (3)，因此只取前 N 名也会使配置网格残缺。
# 当每个预测只有一行时，网格碰巧在采样中完整保留下来，即使步骤 3c 什么也没做，
# 下面的完整性断言也能成立。
ALLOC_GRID = 4

# 各预测的基础夏普比率按降序排列。共有四个预测，因此信号分组的数量超过
# TOP_N_PER_GROUP (3)，最弱的预测在每个阶段都排在前 N 名之外。
# 这个最弱的预测恰好是组群的领先项，因此只能通过步骤 3c 进入样本，
# 其完整网格也只能由步骤 3d 补齐。如果领先项本身就能进入前 N 名，
# 即使删掉将领先项预先加入样本的代码块，下面的所有断言也都能成立。
BASE_SHARPE = {"P1": 1.0, "P2": 0.9, "P3": 0.8, "P_LEADER": 0.1}
LEADER_PRED = "P_LEADER"
LEADER_HASH = f"{LEADER_PRED}_signal_0"

COHORT_SCHEMA = """
    CREATE TABLE cohort_metrics (
        cohort_type TEXT, label TEXT, stage TEXT, leader_hash TEXT
    );
"""


def _build_source_db(path: Path, cohort_schema: str | None = COHORT_SCHEMA) -> None:
    # 中文说明
    # 一个模型族，四个预测，每个预测都有完整的成本/风险网格。
    #
    # 夏普比率的设置使得仅按 (family, stage) 分组取前 N 名时，每个预测的
    # 14 行 risk_overlay 记录只保留 3 行，这正是步骤 3c 必须补齐的不完整行集；
    # 这样的设置也使组群领先项完全落在前 N 名之外。
    #
    # ``cohort_schema`` 是 cohort_metrics 的数据定义语言（DDL）语句，取 None 时则省略该表，
    # 这样就能测试采样器检查表是否存在时的两个分支。
    """One family, four predictions, each with a complete cost/risk grid.

    Sharpe is assigned so top-N-per-(family, stage) alone keeps only 3 of each
    prediction's 14 risk_overlay rows - the partial-set shape step 3c must repair -
    and so the cohort leader is ranked out of top-N entirely.

    ``cohort_schema`` is the DDL for cohort_metrics, or None to omit the table, so the
    two branches of the sampler's existence guard can be exercised.
    """
    db = sqlite3.connect(str(path))
    db.executescript("""
        CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, family TEXT, label TEXT);
        CREATE TABLE prediction_sets (
            prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
        );
        CREATE TABLE prediction_metrics (prediction_hash TEXT, ic REAL);
        CREATE TABLE fold_metrics (prediction_hash TEXT, fold INTEGER);
        CREATE TABLE backtest_runs (
            backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT
        );
        CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, sharpe REAL);
        CREATE TABLE backtest_fold_metrics (backtest_hash TEXT, fold INTEGER);
    """)
    if cohort_schema:
        db.executescript(cohort_schema)
    # 在生产环境中，`label` 位于 training_runs 表中，步骤 3a 按它分区：如果一个模型族
    # 拟合两个标签，就有两个独立的网格；将它们合并排名会让得分较高的标签
    # 占据所有名额。这份测试数据只有一个标签，因此分区与编写下方断言时所用的分区一致；
    # 双标签情形另有专门测试。
    db.execute("INSERT INTO training_runs VALUES ('T1', 'gbm', 'labelA')")
    if cohort_schema:
        # 一个领先项在每个阶段都排在前 N 名之外，只有步骤 3c 能将它纳入
        # 样本；另一个领先项的 leader_hash 从未对应过真实的 backtest_run，
        # 用来模拟采样时被丢弃的领先项。策略分析笔记本通过 leader_hash 执行 JOIN 时，
        # 必须排除后者并保留前者。
        # stage='signal' is part of the leader query's WHERE clause, so a cohort_metrics
        # 表如果缺少该列，步骤 3c 就会抛出异常，无法正常运行。
        cols = cohort_schema.count(",") + 1
        row = ("stagelabel", "labelA", "signal", LEADER_HASH)[-cols:]
        ghost = ("stagelabel", "labelA", "signal", "GHOST_NOT_SAMPLED")[-cols:]
        ph = ",".join(["?"] * cols)
        db.execute(f"INSERT INTO cohort_metrics VALUES ({ph})", row)
        db.execute(f"INSERT INTO cohort_metrics VALUES ({ph})", ghost)
    for pred, base in BASE_SHARPE.items():
        db.execute("INSERT INTO prediction_sets VALUES (?, 'T1', 'validation')", (pred,))
        db.execute("INSERT INTO prediction_metrics VALUES (?, 0.01)", (pred,))
        for stage, n in (
            ("signal", 1),
            ("allocation", ALLOC_GRID),
            ("risk_overlay", RISK_GRID),
            ("cost_sensitivity", COST_GRID),
        ):
            for i in range(n):
                bt = f"{pred}_{stage}_{i}"
                db.execute("INSERT INTO backtest_runs VALUES (?, ?, ?)", (bt, pred, stage))
                db.execute("INSERT INTO backtest_metrics VALUES (?, ?)", (bt, base - i * 0.001))
                db.execute("INSERT INTO backtest_fold_metrics VALUES (?, 0)", (bt,))
    db.commit()
    db.close()


def _sample(tmp_path: Path) -> sqlite3.Connection:
    src_path = tmp_path / "src.db"
    _build_source_db(src_path)
    dst_path = tmp_path / "dst.db"
    src = sqlite3.connect(str(src_path))
    dst = sqlite3.connect(str(dst_path))
    try:
        _populate_sample_db(src, dst, dst_path)
        dst.commit()
    finally:
        src.close()
    return dst


@pytest.mark.parametrize(
    ("stage", "grid"), [("risk_overlay", RISK_GRID), ("allocation", ALLOC_GRID)]
)
def test_top_n_alone_would_keep_a_partial_grid(tmp_path: Path, stage: str, grid: int) -> None:
    # 中文说明
    # 验证触发该缺陷的前提条件，确保一旦源测试数据不再触发这种截取行为，
    # 测试套件就会明确报错，避免测试形同虚设。
    """Pins the defect's precondition, so this suite fails loudly rather than
    vacuously if the source fixture stops exercising the slicing at all."""
    src_path = tmp_path / "src.db"
    _build_source_db(src_path)
    src = sqlite3.connect(str(src_path))
    try:
        kept = src.execute(
            """
            WITH ranked AS (
                SELECT b.backtest_hash, ROW_NUMBER() OVER (
                    PARTITION BY b.stage, t.family ORDER BY ABS(bm.sharpe) DESC
                ) AS rn
                FROM backtest_runs b
                JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
                JOIN training_runs t ON p.training_hash = t.training_hash
                WHERE p.split != 'holdout'
            )
            SELECT COUNT(*) FROM ranked WHERE rn <= 3
              AND backtest_hash LIKE ?
            """,
            (f"P1_{stage}_%",),
        ).fetchone()[0]
    finally:
        src.close()
    assert 0 < kept < grid


def test_the_cohort_leader_is_ranked_out_of_top_n(tmp_path: Path) -> None:
    # 中文说明
    # 这是另一个前提条件。如果领先项有一天仅凭自身排名就能进入前 N 名，
    # 下面的两条断言便不再检验步骤 3c，即使没有这一步也会通过。
    """The other precondition. If the leader ever starts surviving top-N on its own,
    the two assertions below stop testing step 3c and start passing for free."""
    src_path = tmp_path / "src.db"
    _build_source_db(src_path)
    src = sqlite3.connect(str(src_path))
    try:
        kept = src.execute(
            """
            WITH ranked AS (
                SELECT b.backtest_hash, ROW_NUMBER() OVER (
                    PARTITION BY b.stage, t.family ORDER BY ABS(bm.sharpe) DESC
                ) AS rn
                FROM backtest_runs b
                JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
                JOIN training_runs t ON p.training_hash = t.training_hash
                WHERE p.split != 'holdout'
            )
            SELECT COUNT(*) FROM ranked WHERE rn <= 3 AND backtest_hash LIKE ?
            """,
            (f"{LEADER_PRED}_%",),
        ).fetchone()[0]
    finally:
        src.close()
    assert kept == 0, f"{LEADER_PRED} survives top-N on its own; step 3c is not under test"


def test_a_leader_outside_top_n_is_pulled_in_with_its_complete_grid(tmp_path: Path) -> None:
    # 中文说明
    # 步骤 3c 正是为了解决这个问题：笔记本按哈希值锁定的已冻结载体并非
    # 表现最好的载体，因此取前 N 名会将其排除，通过 leader_hash 执行 JOIN 就找不到匹配项。
    """What step 3c exists for: the frozen carrier a notebook pins by hash is not the
    top performer, so top-N drops it and the JOIN through leader_hash finds nothing."""
    dst = _sample(tmp_path)
    try:
        assert dst.execute(
            "SELECT 1 FROM backtest_runs WHERE backtest_hash = ?", (LEADER_HASH,)
        ).fetchone(), f"{LEADER_HASH} was not seeded into the sample"
        for stage, expected in (
            ("allocation", ALLOC_GRID),
            ("risk_overlay", RISK_GRID),
            ("cost_sensitivity", COST_GRID),
        ):
            n = dst.execute(
                "SELECT COUNT(*) FROM backtest_runs WHERE prediction_hash=? AND stage=?",
                (LEADER_PRED, stage),
            ).fetchone()[0]
            assert n == expected, f"{LEADER_PRED}/{stage}: {n} of {expected}"
    finally:
        dst.close()


def test_a_registry_without_cohort_metrics_still_samples(tmp_path: Path) -> None:
    # 中文说明
    # 表存在性检查只为兼容一种情况：注册表版本很旧，早于该表的引入。
    # 这种注册表没有可预先加入样本的领先项，这是正常情况。
    """The one condition the existence guard exists to tolerate: a registry old enough
    to predate the table. It has no leaders to seed, and that is not an error."""
    src_path = tmp_path / "src.db"
    _build_source_db(src_path, cohort_schema=None)
    dst_path = tmp_path / "dst.db"
    src, dst = sqlite3.connect(str(src_path)), sqlite3.connect(str(dst_path))
    try:
        stats = _populate_sample_db(src, dst, dst_path)
        assert stats["status"] == "OK"
        assert stats["backtest_runs_sampled"] > 0
    finally:
        src.close()
        dst.close()


def test_a_cohort_metrics_table_missing_stage_is_not_swallowed(tmp_path: Path) -> None:
    # 中文说明
    # 这里用一般性的表结构漂移为例，代表存在性检查绝不能放过的其他情况。
    # 错误表现为领先项集合为空，却仍然报告采样成功：
    # seed_results.py 中的调用方会读取该集合，以决定保留哪些真实载体产物，
    # 而空集会导致所有这些产物无一例外地再次走合成重写流程。
    """Everything the guard must NOT tolerate, standing in for schema drift generally.
    Reporting a successful sample with an empty leader set is the failure mode: the
    caller in seed_results.py reads that set to decide which real carrier artifacts to
    keep, and an empty one sends every last of them back through the synthetic rewrite.
    """
    src_path = tmp_path / "src.db"
    _build_source_db(
        src_path,
        cohort_schema="CREATE TABLE cohort_metrics (cohort_type TEXT, label TEXT, leader_hash TEXT);",
    )
    dst_path = tmp_path / "dst.db"
    src, dst = sqlite3.connect(str(src_path)), sqlite3.connect(str(dst_path))
    try:
        with pytest.raises(sqlite3.OperationalError, match="stage"):
            _populate_sample_db(src, dst, dst_path)
    finally:
        src.close()
        dst.close()


def test_every_retained_prediction_keeps_its_complete_grid(tmp_path: Path) -> None:
    dst = _sample(tmp_path)
    try:
        retained = [
            row[0]
            for row in dst.execute("SELECT DISTINCT prediction_hash FROM backtest_runs").fetchall()
        ]
        assert retained, "sampling kept no prediction at all"
        for pred in retained:
            for stage, expected in (
                ("allocation", ALLOC_GRID),
                ("risk_overlay", RISK_GRID),
                ("cost_sensitivity", COST_GRID),
            ):
                n = dst.execute(
                    "SELECT COUNT(*) FROM backtest_runs WHERE prediction_hash=? AND stage=?",
                    (pred, stage),
                ).fetchone()[0]
                assert n == expected, f"{pred}/{stage}: {n} of {expected}"
    finally:
        dst.close()


def test_metrics_follow_every_completed_row(tmp_path: Path) -> None:
    # 中文说明
    # 如果已完成的运行记录缺少对应的指标记录，错误到下游才会暴露，采样时不会报错。
    """A completed run row with no metrics row fails downstream, not at the sample."""
    dst = _sample(tmp_path)
    try:
        orphans = dst.execute("""
            SELECT COUNT(*) FROM backtest_runs b
            LEFT JOIN backtest_metrics m ON b.backtest_hash = m.backtest_hash
            WHERE m.backtest_hash IS NULL
        """).fetchone()[0]
        assert orphans == 0
    finally:
        dst.close()


def test_cohort_metrics_keeps_only_sampled_leaders(tmp_path: Path) -> None:
    # 中文说明
    # 下游笔记本与 backtest_runs 执行 JOIN 时，组群记录的 leader_hash 必须能找到匹配项，
    # 否则无论样本的其余部分多么完整，解析已冻结载体都会
    # 直接失败。
    """A cohort row's leader_hash must survive the JOIN a downstream notebook makes
    against backtest_runs, or resolving the frozen carrier fails outright regardless
    of how complete the rest of the sample is."""
    dst = _sample(tmp_path)
    try:
        leaders = {r[0] for r in dst.execute("SELECT leader_hash FROM cohort_metrics").fetchall()}
        assert leaders == {LEADER_HASH}
    finally:
        dst.close()


def _artifact_tree(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "src_run_log"
    (src / "backtest" / "complete").mkdir(parents=True)
    (src / "backtest" / "complete" / "daily_returns.parquet").write_bytes(b"x")
    (src / "backtest" / "complete" / "spec.json").write_text("{}")
    (src / "backtest" / "no_returns").mkdir(parents=True)
    (src / "backtest" / "no_returns" / "spec.json").write_text("{}")
    return src, tmp_path / "dst_run_log"


def test_artifacts_are_placed_for_each_sampled_hash(tmp_path: Path) -> None:
    src, dst = _artifact_tree(tmp_path)
    result = _copy_backtest_artifacts(src, dst, {"complete"})

    assert result == {"copied": 1, "missing_dir": 0, "missing_returns": 0}
    assert (dst / "backtest" / "complete" / "daily_returns.parquet").is_file()
    assert (dst / "backtest" / "complete" / "spec.json").is_file()


def test_a_gap_in_the_source_is_reported_not_swallowed(tmp_path: Path) -> None:
    src, dst = _artifact_tree(tmp_path)
    result = _copy_backtest_artifacts(src, dst, {"complete", "no_returns", "absent"})

    assert result["missing_dir"] == 1
    assert result["missing_returns"] == 1
    assert not (dst / "backtest" / "absent").exists()


def test_a_source_with_no_backtest_dir_reports_every_hash_missing(tmp_path: Path) -> None:
    result = _copy_backtest_artifacts(tmp_path / "nothing", tmp_path / "dst", {"a", "b"})

    assert result == {"copied": 0, "missing_dir": 2, "missing_returns": 0}


def test_a_second_label_keeps_its_own_grid(tmp_path: Path) -> None:
    # 中文说明
    # 这个错误曾导致某个案例研究的测试数据丢失了一个标签的全部记录。
    #
    # `sp500_equity_option_analytics` 声明了五个标签。如果将同一模型族在所有标签上的回测按
    # |Sharpe| 统一排名，前 N 个名额就会全部落到得分碰巧较高的那个标签上，
    # 而得分较低的标签在测试数据中连一条信号阶段的记录都没有。因此，
    # 笔记本读取该标签的基准结果时会一无所获，其 CI 作业也无法通过。只有按标签分区，
    # 每个标签才有各自的排名。
    """The failure that emptied a case study's fixture of one label.

    `sp500_equity_option_analytics` declares five labels. Ranking a family's backtests by
    |Sharpe| across all of them puts every top-N slot in whichever label happens to run
    higher, and the quieter label reaches the fixture with no signal-stage row at all - so a
    notebook that reads its baseline finds nothing and its CI job cannot pass. Partitioning on
    the label is what gives each one its own ranking.
    """
    src_path = tmp_path / "src.db"
    _build_source_db(src_path)
    src = sqlite3.connect(str(src_path))
    # 同一模型族下的第二个标签，其所有记录的得分都低于 labelA 的任何一条记录，
    # 因此忽略标签进行排名时，这个标签的记录一条也不会保留。
    src.execute("INSERT INTO training_runs VALUES ('T2', 'gbm', 'labelB')")
    src.execute("INSERT INTO prediction_sets VALUES ('Q1', 'T2', 'validation')")
    src.execute("INSERT INTO prediction_metrics VALUES ('Q1', 0.005)")
    for i in range(3):
        bt = f"Q1_signal_{i}"
        src.execute("INSERT INTO backtest_runs VALUES (?, 'Q1', 'signal')", (bt,))
        src.execute("INSERT INTO backtest_metrics VALUES (?, ?)", (bt, 0.01 - i * 0.001))
        src.execute("INSERT INTO backtest_fold_metrics VALUES (?, 0)", (bt,))
    src.commit()

    dst = sqlite3.connect(str(tmp_path / "dst.db"))
    try:
        _populate_sample_db(src, dst, tmp_path / "dst.db")
        dst.commit()
        kept = {
            row[0]
            for row in dst.execute(
                "SELECT b.backtest_hash FROM backtest_runs b "
                "JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash "
                "JOIN training_runs t ON p.training_hash = t.training_hash "
                "WHERE t.label = 'labelB' AND b.stage = 'signal'"
            )
        }
    finally:
        src.close()
        dst.close()
    assert kept, "the quieter label kept no signal-stage backtest"
