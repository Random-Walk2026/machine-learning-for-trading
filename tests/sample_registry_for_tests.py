# 中文说明
# 从真实 registry.db 采样数据，生成测试用中间产物。
#
# 从各案例的生产登记库中复制具有代表性的子集到测试数据仓库，使 insight/synthesis/strategy_analysis 等笔记本可以在 CI 中使用真实数据。
#
# 采样方法如下：
# - 模型侧数据表（training_runs、prediction_sets、prediction_metrics、fold_metrics）：体积较小，整表复制。
# - 回测表：对每个“模型族 × 阶段”组合，按夏普比率选取前 N 条，保留全部留出期回测，并将前两条规则保留下来的每个预测对应的 cost_sensitivity 和 risk_overlay 结果完整纳入。另含相应的 backtest_fold_metrics。
#
# 最后一条尤其重要。策略分析笔记本会对所选预测构建声明的全部网格，并检查行数完全相符。如果下游结果只采样一部分，就会让原本通过生产环境验证的约定在测试中失败。
#
# 用法：uv run python tests/sample_registry_for_tests.py 或 uv run python tests/sample_registry_for_tests.py --output ~/ml4t/test-data/intermediates
#
# 写入路径：<--output>/{cs}/run_log/registry.db
"""Sample real registry.db data into test intermediates.

Copies a representative subset from each case study's production registry
into the test-data repo. This gives insight/synthesis/strategy_analysis
notebooks real data to work with in CI.

Sampling strategy:
- Model-side tables (training_runs, prediction_sets, prediction_metrics,
  fold_metrics): copied in full — small enough.
- Backtest tables: top N per (family × stage) by Sharpe, plus ALL holdout
  backtests, plus the COMPLETE cost_sensitivity and risk_overlay set of every
  prediction those two rules retain. Includes corresponding
  backtest_fold_metrics.

The last rule matters: strategy-analysis notebooks plan the full declared grid
for the prediction they select and assert its exact row count, so a partially
sampled downstream set fails a contract production satisfies.

Usage:
    uv run python tests/sample_registry_for_tests.py
    uv run python tests/sample_registry_for_tests.py --output ~/ml4t/test-data/intermediates

Writes to: <--output>/{cs}/run_log/registry.db
"""

import argparse
import contextlib
import shutil
import sqlite3
import sys
from pathlib import Path

try:
    from tests.fixture_registry import (
        capture_backed_prediction_rows,
        restore_backed_prediction_rows,
    )
except ModuleNotFoundError:  # 独立运行，与 generate_intermediates.py 相同
    from fixture_registry import capture_backed_prediction_rows, restore_backed_prediction_rows

REPO_ROOT = Path(__file__).parent.parent
CODE_CS_DIR = REPO_ROOT / "case_studies"

TEST_DATA_ROOT = Path.home() / "ml4t" / "test-data"
DEFAULT_INTERMEDIATES_DIR = TEST_DATA_ROOT / "intermediates"

CASE_STUDY_IDS = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

# 按夏普比率绝对值，为每个“标签、模型族、阶段”组合保留前 N 个回测。
#
# 将标签纳入分组，是因为笔记本会遍历所有已声明标签，并非只使用主标签。一个案例声明了五个标签，在某个阶段某一模型族的 |Sharpe| 最高的三个结果完全可能都归于同一标签。因此，`fwd_dir_5d` 在夹具中曾有十五个训练结果、十五组预测，却一个回测都没有。所有要求每个声明的标签均有基准回测的笔记本就都会失败，因为该夹具根本无法满足条件。若把某标签整个丢掉，得到的就不是缩小版登记库，而是结构不同的登记库。
TOP_N_PER_GROUP = 3

# 按案例列出已发布笔记本明确使用的预测集，格式是笔记本筛选时所用的（模型族、标签、config_name、划分）。仅有登记行还不够：笔记本会检查 run_log/predictions/<hash>/predictions.parquet 是否存在，然后读取该文件。之前登记库样本有行，夹具目录却没有产物；26_mlops_governance/02_online_drift_detection 只要缺少二者之一便会失败。
#
# 这里声明配置，不固定预测哈希。预测哈希按内容寻址，每当案例重新拟合就会变化，而笔记本请求的配置不变。这张表就曾因此过时：2026-09-09 它列出的三个哈希在本机所有登记库中都找不到，导致每个运行至此的案例都抛出异常，固定这些哈希的笔记本在 CI 之外无法运行。现在笔记本固定配置名称并解析哈希，这里也采用同一做法。两份笔记本共四个条目，各自默认指定一个现用模型和一个挑战者，现用模型均为 `ols`；两份笔记本在 `tests/overrides.yaml` 中又都把挑战者覆盖成 `ridge_a10000000.0`。test_sample_registry_for_tests.py 会核实覆盖值与此声明一致。26/02 的覆盖设置只在此声明领先于已部署夹具期间需要，重新生成的 `us_equities_panel` 包含全部四项后即可删除。26/03 的覆盖则不能删除：其默认候选在生产中无法通过晋级检查，夹具内唯一能够通过的候选是 `ridge_a10000000.0`。保留覆盖设置能让 CI 测试晋级分支，而不只是重演生产中的拒绝。
PINNED_PREDICTION_CONFIGS = {
    "us_equities_panel": [
        # 26/02_online_drift_detection 的 OLS_CONFIG，26/03_safe_model_rollout 的 INCUMBENT_CONFIG
        ("linear", "fwd_ret_1d", "ols", "validation"),
        # 26/02_online_drift_detection 的 RIDGE_CONFIG，发布时的默认值
        ("linear", "fwd_ret_1d", "ridge_a1000000.0", "validation"),
        # 26/02_online_drift_detection 的 RIDGE_CONFIG 和 26/03_safe_model_rollout 的 CANDIDATE_CONFIG，二者均由 tests/overrides.yaml 指定
        ("linear", "fwd_ret_1d", "ridge_a10000000.0", "validation"),
        # 26/03_safe_model_rollout 的 CANDIDATE_CONFIG，发布时的默认值
        ("linear", "fwd_ret_1d", "ridge_a100.0", "validation"),
    ],
}

# 对固定的预测产物二次采样时保留的证券数。生产预测每份超过 100 MB，夹具只保留切片。
#
# 该数值是上限，不是必须达到的目标；实际限制通常来自夹具自己的证券池，固定的预测集必须与它取交集。将一条预测流按排名分成多头和空头组合的笔记本，在*每个评估日期*都需要超过 2 × top_k 个证券；否则两端会持有相同资产，各项多空差值都为零。26/03_safe_model_rollout 在生产环境中使用 TOP_K = 100，正因此才在 tests/overrides.yaml 中把它改为 10。如果某个固定产物在某日可用证券数已不超过 2 × TOP_K，应降低这个覆盖值。
PINNED_PREDICTION_SYMBOLS = 200

# 逐案例给出固定产物所必须归属的证券池来源，路径相对于测试数据根目录。最关键的是市场数据 Parquet 文件：26/02_online_drift_detection 从 ML4T_DATA_PATH 重新推导流动性证券池，不依赖中间产物。还要与特征表取交集，因为特征表中没有的预测证券无法连接到特征。证券代码列由各文件的模式解析，不硬编码：这份市场数据 Parquet 仍使用旧名 `ticker`；如果正式快照改用 `symbol`，应该仍能重新生成夹具。
#
# 此处与*整份*文件取交集，不局限于笔记本计算平均日成交额（ADV）的窗口。若在这里重写 get_liquid_universe，就会让采样器依赖一份笔记本的流动性规则，规则一变便过时。如果证券池通过这里的检查、却在实际连接时缩水，笔记本内设置的覆盖广度下限会检出。
PINNED_UNIVERSE_SOURCES = {
    "us_equities_panel": [
        "data/equities/market/us_equities/us_equities.parquet",
        "intermediates/us_equities_panel/features/financial.parquet",
    ],
}

# 列的优先级遵循 data/equities/loader.py:69：两列同时存在时使用 `ticker`。如果这里优先选 `symbol`，生成夹具证券池时使用的列就与笔记本加载时不一致。
SYMBOL_COLUMN_CANDIDATES = ("ticker", "symbol")

# 用于评估预测产物的实际结果。固定产物除了键一致，实际结果也必须逐行一致，参见 preflight_pinned_predictions。
PREDICTION_TARGET_COLUMN = "actual"


def _has_table(connection, table: str) -> bool:
    # 中文说明
    # 登记库中是否确实存在这张表。
    #
    # 单元测试构造的简化登记库只含待测案例需要的表；早于某张表建立时间的正式登记库也会呈现相同结构。
    """Whether the registry carries this table at all.

    The stub registries the unit tests build carry only the tables the case under
    test needs, and a canonical registry predating a table has the same shape.
    """
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def _copy_rows(src, dst, table: str, rows: list) -> int:
    # 中文说明
    # 将各行插入目标表，并正确引用列名。
    """Insert rows into dst table with proper column quoting."""
    if not rows:
        return 0
    cols = [d[0] for d in src.execute(f"SELECT * FROM {table} LIMIT 1").description]
    quoted = [f'"{c}"' for c in cols]
    ph = ",".join(["?"] * len(cols))
    dst.executemany(f"INSERT OR IGNORE INTO {table} ({','.join(quoted)}) VALUES ({ph})", rows)
    return len(rows)


def rejected_output_root(intermediates_dir: Path) -> str | None:
    # 中文说明
    # 返回禁止向该输出根目录写入的原因；允许时返回 None。
    #
    # 在打开源文件前，每一项目标文件都会先被解除链接。生产 registry.db 大小为 43–180 MB，且被 Git 忽略，因此若错误地将案例目录树设为输出目标，就会销毁唯一权威结果库，没有备份可供恢复。
    #
    # 有两条规则。第一，根目录不得是名为 ``case_studies`` 的目录，也不得位于这种目录之内。在工作树中，``CODE_CS_DIR`` 是工作树本身的目录，而正式登记库位于 ~/ml4t/artifacts，仅比较路径是否完全相同，仍可能放行覆盖操作。第二，在解析途经的所有符号链接后，任何目标都不得指向生产登记库。各智能体工作树特意将各案例的 ``run_log`` 链接到正式目录，以共享同一个权威结果源，因此目标路径含符号链接在这里很常见。创建或删除任何内容之前都要检查这两条规则。
    """Return why this output root must not be written to, or None.

    Each destination is unlinked before its source is opened, and a production
    registry.db is 43-180 MB and gitignored, so a run pointed at a case-study tree
    destroys the results SSOT with nothing to restore it from.

    Two rules. The root may not be, or sit inside, any directory named
    ``case_studies``: in a worktree ``CODE_CS_DIR`` is the worktree's own tree while
    the canonical registries are the ones in ~/ml4t/artifacts, so path equality alone
    would let a run write over them. And no destination may land on a production
    registry once every symlink along it is followed - the per-agent worktree setup
    symlinks each case study's ``run_log`` to the canonical one precisely so the
    results source of truth is shared, which makes a symlinked destination the
    normal case here rather than an exotic one. Both are checked before anything is
    created or removed.
    """
    resolved = intermediates_dir.resolve()
    if any(part.name == "case_studies" for part in (resolved, *resolved.parents)):
        return (
            f"{resolved} is inside a case_studies tree, where each destination is a "
            "production registry.db that this script unlinks before reading"
        )
    for cs_id in CASE_STUDY_IDS:
        src_db = (CODE_CS_DIR / cs_id / "run_log" / "registry.db").resolve()
        dst_db = (resolved / cs_id / "run_log" / "registry.db").resolve()
        if dst_db == src_db:
            return f"{resolved} resolves onto the source registry at {src_db}"
        if any(part.name == "case_studies" for part in dst_db.parents):
            return (
                f"{resolved}/{cs_id}/run_log resolves into a case_studies tree "
                f"({dst_db}), whose registry this script unlinks before reading"
            )
    return None


def sample_registry(cs_id: str, intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR) -> dict:
    # 中文说明
    # 从生产登记库采样到测试中间目录，并返回统计结果。
    """Sample from production registry into test intermediates. Returns stats."""
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    if not src_db.exists():
        return {"status": "SKIP", "reason": "no source registry.db"}
    if reason := rejected_output_root(intermediates_dir):
        raise ValueError(
            f"Refusing to sample {cs_id}: {reason}. Point --output at the test-data "
            "repo's intermediates/ directory."
        )

    dst_dir = intermediates_dir / cs_id / "run_log"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_db = dst_dir / "registry.db"

    # 在改写登记库、相关行被丢掉之前，先读取标识夹具中已有产物的行。下面有意不删除 `run_log/predictions/`：只有某次生成过程会写出这些产物，其他步骤都不会补写。如果只从生产库重建登记库，这些产物就都无法定位，因为所有读取方都要通过登记库中的哈希解析预测。
    backed = capture_backed_prediction_rows(dst_db, intermediates_dir / cs_id)

    # 删除旧数据库，从头生成。产物目录也一并移除，因为它们以 backtest_hash 为键。如果重新采样导致哈希变化，旧世代的目录就会与新目录并存。
    dst_db.unlink(missing_ok=True)
    shutil.rmtree(dst_dir / "backtest", ignore_errors=True)
    shutil.rmtree(dst_dir / "training", ignore_errors=True)

    src = sqlite3.connect(str(src_db))
    try:
        dst = sqlite3.connect(str(dst_db))
        try:
            stats = _populate_sample_db(src, dst, dst_db)
        finally:
            dst.close()
    finally:
        src.close()

    restored = restore_backed_prediction_rows(dst_db, backed)
    stats["fixture_rows_restored"] = sum(restored.values())

    sampled = stats.pop("sampled_hashes", set())
    artifacts = _copy_backtest_artifacts(src_db.parent, dst_dir, sampled)
    stats["backtest_artifact_dirs"] = artifacts["copied"]
    stats["backtest_artifacts_missing_dir"] = artifacts["missing_dir"]
    stats["backtest_artifacts_missing_returns"] = artifacts["missing_returns"]
    training = _copy_training_artifacts(src_db.parent, dst_dir, stats.pop("training_hashes", set()))
    stats["training_artifact_dirs"] = training["copied"]
    stats["training_artifacts_missing_dir"] = training["missing_dir"]
    return stats


def _populate_sample_db(src, dst, dst_db) -> dict:
    stats: dict = {}

    # 1. 从源库复制模式（导出 CREATE 语句）
    schema_sql = []
    for row in src.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall():
        schema_sql.append(row[0])
    for sql in schema_sql:
        dst.execute(sql)

    # 同时复制索引
    for row in src.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"
    ).fetchall():
        with contextlib.suppress(sqlite3.OperationalError):
            dst.execute(row[0])

    # 2. 完整复制模型侧的表。
    #
    # 这里原本还应包含 `prediction_coverage`。此前只有在候选集合建好后才检查完整性，所以没人发现遗漏。没有对应行时，`PredictionResult.completeness` 会返回“no prediction_coverage row”；`BacktestResult.completeness` 又会调用它，于是夹具内每个回测都被判为不完整。当调用者先过滤完整性、再统计覆盖情况时，便找不到任何标签的可排名行，并报告扫描未完成。仅 `sp500_equity_option_analytics` 一例，生产库就有 1405 行。
    #
    # 跳过源库没有的表。所有正式登记库都包含这五张表，但单元测试构造的简化库只包含用例所需的表。此前强制要求 `prediction_coverage` 存在，导致七个测试失败。`test_prediction_coverage_rows_match_prediction_sets` 会对*实际发布的夹具*断言每个预测都有一条覆盖记录，真实登记库缺表应在那里检出。
    for table in [
        "training_runs",
        "prediction_sets",
        "prediction_metrics",
        "prediction_coverage",
        "fold_metrics",
    ]:
        if not src.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone():
            stats[table] = 0
            continue
        rows = src.execute(f"SELECT * FROM {table}").fetchall()
        n = _copy_rows(src, dst, table, rows)
        stats[table] = n

    # 3. 回测采样：每个（模型族、阶段）按 |Sharpe| 取前 N 个，并纳入所有留出期回测。先收集选中回测的哈希。
    sampled_bt_hashes = set()

    # 3a. 按标签 × 模型族 × 阶段取前 N 项（验证期回测）
    top_n_sql = """
        WITH ranked AS (
            SELECT
                b.backtest_hash,
                b.stage,
                t.family,
                t.label,
                bm.sharpe,
                ROW_NUMBER() OVER (
                    PARTITION BY b.stage, t.family, t.label
                    ORDER BY ABS(bm.sharpe) DESC
                ) AS rn
            FROM backtest_runs b
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE p.split != 'holdout'
        )
        SELECT backtest_hash FROM ranked WHERE rn <= ?
    """
    for row in src.execute(top_n_sql, (TOP_N_PER_GROUP,)).fetchall():
        sampled_bt_hashes.add(row[0])

    # 3b. 纳入全部留出期回测
    holdout_sql = """
        SELECT b.backtest_hash
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        WHERE p.split = 'holdout'
    """
    for row in src.execute(holdout_sql).fetchall():
        sampled_bt_hashes.add(row[0])

    # 3c. 为每个标签的队列领先者纳入*完整*回测网格（所有阶段）。策略分析笔记本通过 cohort_metrics(cohort_type='stagelabel', stage='signal') 解析出这个已冻结的承载结果，查询与采用 `_baseline_leaders` 方式的笔记本相同。对每个（模型族、阶段）只取前 N 项，不能保证这一特定预测被保留：它未必在每个阶段都能进入其模型族按 |Sharpe| 排列的前列。如果笔记本固定校验该领先者自身的配置、成本和风险网格行数，采样不完整就会导致失败，尽管生产库满足约定。此时实际测到的是夹具自身的采样缺陷。
    leader_sql = """
        SELECT DISTINCT b.prediction_hash
        FROM cohort_metrics c
        JOIN backtest_runs b ON b.backtest_hash = c.leader_hash
        WHERE c.cohort_type = 'stagelabel' AND c.stage = 'signal'
    """
    # 引入 cohort_metrics 之前的登记库没有相应的表可读，这也是该步骤唯一可容许的缺失。笼统捕获 OperationalError 还会吞掉模式变化、数据库锁定、或者 leader_sql 中的拼写错误，最终在未纳入任何队列领先者时仍报告采样成功。
    src_has_cohort_metrics = (
        src.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cohort_metrics'"
        ).fetchone()
        is not None
    )
    leader_prediction_hashes: set = set()
    if src_has_cohort_metrics:
        leader_prediction_hashes = {row[0] for row in src.execute(leader_sql).fetchall()}
    if leader_prediction_hashes:
        ph_list = list(leader_prediction_hashes)
        full_grid_sql = """
            SELECT backtest_hash FROM backtest_runs
            WHERE prediction_hash IN ({placeholders})
        """
        for i in range(0, len(ph_list), 500):
            batch = ph_list[i : i + 500]
            sql = full_grid_sql.format(placeholders=",".join(["?"] * len(batch)))
            for row in src.execute(sql, batch).fetchall():
                sampled_bt_hashes.add(row[0])

    # 3d. 补全截至目前采样到的每个预测的下游结果。
    #
    # 每个（模型族、阶段）的前 N 项会分散在不同预测中，可能保留了某预测的信号和配置行，却只留下几条 cost_sensitivity 和 risk_overlay 结果。策略分析笔记本对选中的预测会构建完整声明的网格（全部 14 种固定风险控制和整个成本网格），并核对精确行数。如果结果不完整，夹具就无法满足生产登记库实际满足的约定，测到的是自身的采样缺陷。因此，每个被保留预测都必须连同完整的下游结果一起纳入。除 cost_sensitivity/risk_overlay，还包括 'allocation'：投资组合管理笔记本若固定检查某个预测的配置网格行数，也需要与另外两个阶段相同的完整性保证。
    downstream_sql = """
        SELECT backtest_hash FROM backtest_runs
        WHERE stage IN ('allocation', 'cost_sensitivity', 'risk_overlay')
          AND prediction_hash IN (
              SELECT DISTINCT prediction_hash FROM backtest_runs
              WHERE backtest_hash IN ({placeholders})
          )
    """
    seed_hashes = list(sampled_bt_hashes)
    for i in range(0, len(seed_hashes), 500):
        batch = seed_hashes[i : i + 500]
        sql = downstream_sql.format(placeholders=",".join(["?"] * len(batch)))
        for row in src.execute(sql, batch).fetchall():
            sampled_bt_hashes.add(row[0])

    stats["backtest_runs_sampled"] = len(sampled_bt_hashes)
    stats["sampled_hashes"] = sampled_bt_hashes
    # 收集夹具所包含的全部训练运行，不能只取为已采样回测提供预测的运行。第 2 步会完整复制 `training_runs`，按 IC 选择排名第 1 的读者可能会选中一项从未参与任何回测的训练运行。
    stats["training_hashes"] = {
        row[0] for row in src.execute("SELECT DISTINCT training_hash FROM training_runs")
    }

    # 3d. 复制已采样回测的数据（运行、指标、fold_metrics）
    if sampled_bt_hashes:
        hash_list = list(sampled_bt_hashes)
        batch_size = 500

        for table in ["backtest_runs", "backtest_metrics", "backtest_fold_metrics"]:
            count = 0
            for i in range(0, len(hash_list), batch_size):
                batch = hash_list[i : i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                rows = src.execute(
                    f"SELECT * FROM {table} WHERE backtest_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                count += _copy_rows(src, dst, table, rows)
            stats[table] = count

        # 3e. 复制 leader_hash 已被采样保留的 cohort_metrics 行。策略分析、投资组合、成本或风险笔记本通过 cohort_metrics(cohort_type='stagelabel'|'label', ...) JOIN backtest_runs ON leader_hash 找到已冻结的承载结果。如果这里的表为空，JOIN 就得不到任何行，无论 backtest_runs 的样本多完整，所有这些笔记本都会抛出“no frozen carrier”。只需按 leader_hash 是否属于样本过滤：领先者未被采样的行，在下游做同样的连接也会失败，因此像外键约束一样将其剔除正合适。
        count = 0
        if _has_table(src, "cohort_metrics"):
            for i in range(0, len(hash_list), batch_size):
                batch = hash_list[i : i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                rows = src.execute(
                    f"SELECT * FROM cohort_metrics WHERE leader_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                count += _copy_rows(src, dst, "cohort_metrics", rows)
        stats["cohort_metrics"] = count

        # 3f. 对两侧均被保留的配对复制 backtest_paired_metrics。只有挑战者和基准两边的回测都在夹具中，比较行才可读取：challenger_hash 有指向 backtest_runs 的外键，所有读取方也用同样方式解析 benchmark_hash。过去只复制了表模式，没有复制任何行，策略分析笔记本比较候选与基准时便什么都找不到，无法区分“没有计算”和“没有采入”。
        count = 0
        if _has_table(src, "backtest_paired_metrics"):
            # benchmark_hash 没有外键，因此在这里过滤配对，不能交给 SQLite。指向样本已丢弃基准的行，会被理解成与一个不存在的回测作比较。
            benchmark_index = [
                column[0]
                for column in src.execute(
                    "SELECT * FROM backtest_paired_metrics LIMIT 0"
                ).description
            ].index("benchmark_hash")
            for i in range(0, len(hash_list), batch_size):
                batch = hash_list[i : i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                rows = src.execute(
                    "SELECT * FROM backtest_paired_metrics "
                    f"WHERE challenger_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                rows = [row for row in rows if row[benchmark_index] in sampled_bt_hashes]
                count += _copy_rows(src, dst, "backtest_paired_metrics", rows)
        stats["backtest_paired_metrics"] = count

    # 4. 完整复制 causal_runs。各行以 causal_hash 为键，不依赖任何采样的回测或预测，因此无须按它们过滤。以前只有模式、没有行，但 15_causal_estimation 会读取它。每次因果估计笔记本运行只有一行，所以整表复制也很小。
    count = 0
    if _has_table(src, "causal_runs"):
        rows = src.execute("SELECT * FROM causal_runs").fetchall()
        count = _copy_rows(src, dst, "causal_runs", rows)
    stats["causal_runs"] = count

    dst.commit()

    stats["file_size_kb"] = dst_db.stat().st_size // 1024
    stats["status"] = "OK"
    return stats


# 下游笔记本按哈希读取的每项回测产物。配对和队列的不确定性根据 daily_returns 计算，spec.json 记录运行本身的来源。更大的文件不纳入夹具。
_BACKTEST_ARTIFACTS = ("daily_returns.parquet", "spec.json")


def _copy_backtest_artifacts(src_run_log: Path, dst_run_log: Path, hashes: set) -> dict:
    # 中文说明
    # 把每项采样回测的产物目录复制到样本记录旁。
    #
    # 登记库中有行，``run_log/backtest/<hash>/`` 却不存在，比缺行更难排查：选择阶段仍会选中它，直到远离问题根源的下游读取时才失败。过去仓库内没有自动放置这些文件的步骤，只能手动保持行和产物目录同步，一旦只重新采样登记库，两者就会脱节。
    #
    # 返回已复制与缺失数量。若某哈希没有源目录或缺少 ``daily_returns.parquet``，应报告，不能悄然跳过。如果在这里吞掉问题，就会在更上一层重演“远离根源才读取失败”的情形。
    """Copy each sampled backtest's artifact dir next to the sampled rows.

    A registry row whose ``run_log/backtest/<hash>/`` is absent is worse than a
    missing row: selection still reaches it and the read fails downstream, far from
    the cause. Nothing in the repo used to place these, so the fixture's rows and its
    artifact dirs were kept in step by hand and drifted apart whenever the registry
    was re-sampled alone.

    Returns copied/missing counts. A hash whose source dir or ``daily_returns.parquet``
    is absent is reported rather than skipped in silence - swallowing it here recreates
    the same read-fails-far-from-the-cause shape one layer up.
    """
    src_bt = src_run_log / "backtest"
    if not src_bt.is_dir():
        return {"copied": 0, "missing_dir": len(hashes), "missing_returns": 0}
    dst_bt = dst_run_log / "backtest"
    copied = 0
    missing_dir = 0
    missing_returns = 0
    for backtest_hash in hashes:
        src_dir = src_bt / backtest_hash
        if not src_dir.is_dir():
            missing_dir += 1
            continue
        dst_dir = dst_bt / backtest_hash
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in _BACKTEST_ARTIFACTS:
            src_file = src_dir / name
            if src_file.is_file():
                shutil.copy2(src_file, dst_dir / name)
            elif name == "daily_returns.parquet":
                missing_returns += 1
        copied += 1
    return {"copied": copied, "missing_dir": missing_dir, "missing_returns": missing_returns}


# : 训练目录中体积小、会被笔记本读取的文件。有意省略 `models/`：它包含拟合好的权重，本仓库内没有读取方需要打开，而纳入这些文件会给夹具仓库增添数 GB 数据。
_TRAINING_ARTIFACTS = ("learning_curves.parquet", "fold_metrics.parquet", "spec.json")


def _copy_training_artifacts(src_run_log: Path, dst_run_log: Path, hashes: set) -> dict:
    # 中文说明
    # 把每个已保留训练运行的小型产物复制到其记录旁。
    #
    # 这与上面的回测目录问题相同。此前同样没有步骤写入这些文件，因此更久才被发现：`training_runs` 是整表复制，选择阶段会选中某哈希，然而它的 `run_log/training/<hash>/` 从未被写出，直到下游读取时才失败。夹具第一次向 `12_gradient_boosting/12_case_study_insights` 提供 `sp500_equity_option_analytics` 行时，就触发了 `missing learning curve for 036284a71530`。行存在，目录却不存在。
    #
    # 如果哈希没有源目录，只计入缺失数，不抛出异常。`training_runs` 包含来自预览和已被取代世代的行，它们的产物从未被保留。如果因此拒绝生成夹具，就无法处理任何真实登记库。
    """Copy each retained training run's small artifacts next to its rows.

    Same failure as the backtest dirs one layer up, and it went unnoticed longer because
    nothing placed these either: `training_runs` is copied in full, so selection reaches a
    hash whose `run_log/training/<hash>/` was never written, and the read fails far from the
    cause. `12_gradient_boosting/12_case_study_insights` raised `missing learning curve for
    036284a71530` the first time the fixture gave it a `sp500_equity_option_analytics` row -
    the row was there, the directory was not.

    A hash with no source dir is counted rather than raised: `training_runs` holds rows from
    preview and superseded generations whose artifacts were never kept, and refusing to build
    a fixture over those would refuse every real registry.
    """
    src_tr = src_run_log / "training"
    if not src_tr.is_dir():
        return {"copied": 0, "missing_dir": len(hashes)}
    dst_tr = dst_run_log / "training"
    copied = 0
    missing_dir = 0
    for training_hash in hashes:
        src_dir = src_tr / training_hash
        if not src_dir.is_dir():
            missing_dir += 1
            continue
        dst_dir = dst_tr / training_hash
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in _TRAINING_ARTIFACTS:
            src_file = src_dir / name
            if src_file.is_file():
                shutil.copy2(src_file, dst_dir / name)
        copied += 1
    return {"copied": copied, "missing_dir": missing_dir}


def _copy_rows_onto_existing_schema(src, dst, table: str, where_col: str, value) -> int:
    # 中文说明
    # 在模式已经产生差异的数据库之间复制匹配的行。
    #
    # 即使夹具登记库创建于生产模式新增某列之前，仍然可以使用。因此只投影目标库实际具有的列，不会因为缺少新增列而失败。
    """Copy matching rows across schemas that have drifted apart.

    A fixture registry written before a column was added to the production
    schema is still usable, so this projects onto the columns the destination
    actually has rather than failing on the ones it does not.
    """
    dst_cols = [row[1] for row in dst.execute(f"PRAGMA table_info({table})")]
    src_cols = {row[1] for row in src.execute(f"PRAGMA table_info({table})")}
    shared = [c for c in dst_cols if c in src_cols]
    if not shared:
        return 0
    quoted = ",".join(f'"{c}"' for c in shared)
    rows = src.execute(f"SELECT {quoted} FROM {table} WHERE {where_col} = ?", (value,)).fetchall()
    if not rows:
        return 0
    ph = ",".join(["?"] * len(shared))
    before = dst.total_changes
    dst.executemany(f"INSERT OR IGNORE INTO {table} ({quoted}) VALUES ({ph})", rows)
    # 目标中已存在的行将被忽略，不会覆盖。统计应报告数据库实际插入的行数，而非尝试写入的行数。
    return dst.total_changes - before


def _pinned_prediction_universe(
    src_pred_dir: Path, hashes: list[str], universe_sources: list[Path]
) -> list[str]:
    # 中文说明
    # 所有固定产物和夹具自身的数据必须共享同一个证券池。
    #
    # 这里有两条约束。遗漏任何一条，都可能出现夹具通过测试、实际却没测到有效内容的情况。
    #
    # 每个固定产物都必须包含*相同的证券*；否则笔记本连接两个预测流时，比较的会是不同证券池。读取排序最靠前的任意夹具产物的证券池，无法保证这一点：未固定的 us_equities_panel 产物包含 8 只证券，OLS 产物包含 50 只，两者仅有 2 只重合。
    #
    # 证券还必须在夹具自身的数据覆盖范围内。消费这些产物的笔记本会从市场数据 Parquet 重新推导流动性证券池并取交集。因此，只从生产预测挑选的集合可能通过第一项检查，在第二项却急剧缩水：曾将生产交集按字母顺序截取 50 只证券，与夹具的 56 只证券仅在 AAL 和 AAPL 上重合。这样每个日期只剩两项资产，导致每个横截面相关系数从数学上必为 +/-1。
    #
    # 每个数据源都必须可用。悄悄跳过某个缺失来源，会重新退回按字母顺序截取的做法，恰好再造出上述问题夹具。
    """One universe shared by every pinned artifact and by the fixture's own data.

    Two constraints, and missing either one produces a fixture that passes while
    measuring nothing.

    Every pinned artifact must carry the *same* symbols, or a notebook joining two
    prediction streams compares different universes. Reading the universe off
    whichever fixture artifact sorted first did not give that: the non-pinned
    us_equities_panel artifacts carry 8 symbols against the OLS artifact's 50,
    sharing 2.

    And those symbols must be ones the fixture's own data covers. The consuming
    notebooks re-derive a liquid universe from the market-data parquet and
    intersect, so a set chosen only from production predictions survives the
    first check and collapses at the second: truncating the production
    intersection alphabetically gave 50 symbols that met the 56-symbol fixture
    universe in AAL and AAPL alone, which would have left two assets per date and
    made every cross-sectional correlation +/-1 by construction.

    Every source is required. Skipping a missing one would silently fall back to
    the alphabetical truncation that produced exactly that fixture.
    """
    import polars as pl

    common: set[str] | None = None
    for prediction_hash in hashes:
        src = src_pred_dir / prediction_hash / "predictions.parquet"
        if not src.exists():
            continue
        symbols = set(pl.read_parquet(src, columns=["symbol"])["symbol"].unique().to_list())
        common = symbols if common is None else (common & symbols)
    if not common:
        raise ValueError(
            f"Pinned prediction hashes {hashes} share no symbols in {src_pred_dir}; "
            "a fixture built from them would compare different universes."
        )
    for path in universe_sources:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing, and it declares part of the universe the consuming "
                f"notebooks join against. Continuing without it would pick symbols "
                f"alphabetically and leave the notebooks with almost none of them."
            )
        schema = pl.read_parquet_schema(path)
        column = next((c for c in SYMBOL_COLUMN_CANDIDATES if c in schema), None)
        if column is None:
            raise ValueError(
                f"{path} carries none of {SYMBOL_COLUMN_CANDIDATES}, so the universe it "
                f"declares cannot be read."
            )
        covered = set(pl.read_parquet(path, columns=[column])[column].unique().to_list())
        common &= covered
        if not common:
            raise ValueError(
                f"No pinned prediction symbol survives the intersection with {path}; "
                "the notebooks join against it and would be left with nothing."
            )
    return sorted(common)[:PINNED_PREDICTION_SYMBOLS]


def _resolve_pinned_hashes(cs_id: str, src_db: Path) -> dict[str, tuple[str, str, str, str]]:
    # 中文说明
    # 将每个声明的配置映射为生产库中相应预测的哈希。
    #
    # 取最新记录，与使用这些产物的笔记本遵循相同规则。如果某声明配置没有任何预测集，就抛出异常：要么笔记本固定了该案例从未生成的内容，要么上面的声明已经过时。两种情况都应使夹具生成失败。
    """Map each declared configuration to the prediction hash production holds for it.

    Most recent wins, which is the rule the consuming notebooks apply. Raises when a
    declared configuration has no prediction set: that means either the notebook pins
    something this case study never produced, or the declaration above is out of date,
    and both are worth failing the fixture build over.
    """
    resolved: dict[str, tuple[str, str, str, str]] = {}
    connection = sqlite3.connect(str(src_db))
    try:
        for identity in PINNED_PREDICTION_CONFIGS.get(cs_id, []):
            family, label, config_name, split = identity
            row = connection.execute(
                "SELECT ps.prediction_hash FROM training_runs tr "
                "JOIN prediction_sets ps ON tr.training_hash = ps.training_hash "
                "WHERE tr.family = ? AND tr.label = ? AND tr.config_name = ? AND ps.split = ? "
                "ORDER BY tr.created_at DESC LIMIT 1",
                identity,
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"{cs_id}: no {split} prediction set for {family}/{config_name} on "
                    f"{label}. A notebook pins a configuration this case study does not hold."
                )
            resolved[str(row[0])] = identity
    finally:
        connection.close()
    return resolved


def ensure_pinned_predictions(cs_id: str, intermediates_dir: Path) -> dict:
    # 中文说明
    # 确保每个固定哈希既有登记行，也有实际写出的产物文件。
    #
    # 此操作具有幂等性，也可安全用于并非由采样器刚写出的夹具。登记行只增不覆盖，而固定产物每次都会重写，因为它们只有在共享同一证券池时才有意义，若遗留一份来自旧证券池的产物就会悄悄破坏这一条件。
    """Give every pinned hash both a registry row and a materialized artifact.

    Idempotent, and safe to run against a fixture the sampler did not just write.
    Registry rows are additive; the pinned artifacts are rewritten every time,
    because they only mean anything as a set that shares one universe and an
    artifact left over from an earlier universe would silently break that.
    """
    import polars as pl

    declared = PINNED_PREDICTION_CONFIGS.get(cs_id, [])
    if not declared:
        return {"pinned": 0}
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    dst_db = intermediates_dir / cs_id / "run_log" / "registry.db"
    if not src_db.exists() or not dst_db.exists():
        return {"pinned": 0, "reason": "no registry"}

    pinned = _resolve_pinned_hashes(cs_id, src_db)
    hashes = list(pinned)

    src_pred_dir = CODE_CS_DIR / cs_id / "run_log" / "predictions"
    dst_pred_dir = intermediates_dir / cs_id / "run_log" / "predictions"
    parent_resolved = dst_pred_dir.parent.resolve()
    if any(part.name == "case_studies" for part in (parent_resolved, *parent_resolved.parents)):
        raise ValueError(
            f"{cs_id}: {dst_pred_dir} sits under {parent_resolved}, inside a case_studies "
            f"tree. Refusing to create prediction directories in production."
        )
    dst_pred_dir.mkdir(parents=True, exist_ok=True)

    # 声明的数据源位于测试数据根目录下，而夹具中间产物只是其中一个子目录。仅在输出目标确实是仓库自身的 intermediates/ 时，向上一级才能推得该根目录。因此要明确检查这一条件，不能悄悄去读取其他目录的同级目录。
    if intermediates_dir.name != "intermediates":
        raise ValueError(
            f"{intermediates_dir} is not named 'intermediates', so the test-data root the "
            f"universe sources are relative to cannot be derived from it. Point --output at "
            f"<test-data-root>/intermediates."
        )
    test_data_root = intermediates_dir.parent
    universe_sources = [test_data_root / rel for rel in PINNED_UNIVERSE_SOURCES.get(cs_id, [])]
    if not universe_sources:
        raise ValueError(
            f"{cs_id} pins prediction hashes but declares no PINNED_UNIVERSE_SOURCES. "
            "Without one the pinned symbols need not be ones the notebooks can join to."
        )
    universe = _pinned_prediction_universe(src_pred_dir, hashes, universe_sources)
    rows_added = 0
    artifacts_written = 0
    min_per_date = len(universe)
    prepared: list = []
    src = sqlite3.connect(str(src_db))
    dst = sqlite3.connect(str(dst_db))
    try:
        for prediction_hash, expected_identity in pinned.items():
            training_hash = src.execute(
                "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
                (prediction_hash,),
            ).fetchone()
            if training_hash is None:
                raise ValueError(
                    f"{cs_id}: the resolved prediction hash {prediction_hash} has no "
                    f"prediction_sets row. The registry contradicts itself."
                )
            for table, column, value in (
                ("training_runs", "training_hash", training_hash[0]),
                ("prediction_sets", "prediction_hash", prediction_hash),
                ("prediction_metrics", "prediction_hash", prediction_hash),
            ):
                rows_added += _copy_rows_onto_existing_schema(src, dst, table, column, value)

            # INSERT OR IGNORE 会保留目标库中的冲突行，所以只检查连接是否返回*某些结果*，旧行也能通过。应对照声明的标识检查两个登记库：目标库是笔记本实际读取的地方，而如果生产源库已经偏离声明，不检查就会原样复制出笔记本仍拒绝的夹具。
            identity_sql = (
                "SELECT tr.family, tr.label, tr.config_name, ps.split "
                "FROM training_runs tr JOIN prediction_sets ps "
                "ON tr.training_hash = ps.training_hash WHERE ps.prediction_hash = ?"
            )
            for label, conn in (("production", src), ("fixture", dst)):
                got = conn.execute(identity_sql, (prediction_hash,)).fetchone()
                if got != expected_identity:
                    raise RuntimeError(
                        f"{cs_id}: the {label} registry resolves {prediction_hash} to {got}, "
                        f"not the declared {expected_identity}. The consuming notebook filters "
                        f"on exactly these columns, so it would reject this hash."
                    )

            src_parquet = src_pred_dir / prediction_hash / "predictions.parquet"
            if not src_parquet.exists():
                raise FileNotFoundError(
                    f"{cs_id}: pinned prediction set {prediction_hash} has a registry row "
                    f"but no artifact at {src_parquet}"
                )
            frame = pl.read_parquet(src_parquet).filter(pl.col("symbol").is_in(universe))
            if frame.is_empty():
                raise ValueError(
                    f"{cs_id}: {prediction_hash} carries no rows for the shared universe"
                )
            dst_parquet = dst_pred_dir / prediction_hash / "predictions.parquet"
            # 前置检查已经解析路径并排除了不安全目标，此处可安全创建目录。
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            per_date = frame.group_by("timestamp").agg(pl.col("symbol").n_unique().alias("n"))
            min_per_date = min(min_per_date, int(per_date["n"].min()))
            prepared.append((dst_parquet, frame))

        # 所有哈希都通过登记标识校验并成功产生数据框后，才替换任何文件。这些产物只有作为共享同一证券池的一组数据时才有意义。如果循环中途抛错且已开始写入，就会导致一部分更新为本次版本、剩余部分仍为旧版本。数据库事务回滚无法撤销这类文件变更。
        staged: list[tuple[Path, Path]] = []
        try:
            for dst_parquet, frame in prepared:
                tmp = dst_parquet.with_suffix(".parquet.tmp")
                # 写入前先登记待清理的路径，以确保即使写入失败留下残缺文件，也仍能清除。
                staged.append((tmp, dst_parquet))
                frame.write_parquet(tmp)
        except BaseException:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)
            raise
        for tmp, dst_parquet in staged:
            tmp.replace(dst_parquet)
            artifacts_written += 1
        dst.commit()
    finally:
        dst.close()
        src.close()
    return {
        "pinned": len(hashes),
        "pinned_rows": rows_added,
        "pinned_artifacts": artifacts_written,
        "pinned_symbols": len(universe),
        "pinned_min_symbols_per_date": min_per_date,
    }


def preflight_pinned_predictions(cs_id: str, intermediates_dir: Path) -> None:
    # 中文说明
    # 在写入任何内容前，先核清某个案例的所有固定哈希。
    #
    # 失败时直接抛出异常，而非返回判断结果。因此即使调用者跳过前置检查，仍会遇到相同的错误，只是更晚才发生，届时目标内容已经改动。
    """Decide everything about a case study's pinned hashes before writing anything.

    Raises rather than returning a verdict, so a caller that skips it still hits
    the same failures - just later, once the destination has been mutated.
    """
    if not PINNED_PREDICTION_CONFIGS.get(cs_id):
        return
    if intermediates_dir.name != "intermediates":
        raise ValueError(
            f"{intermediates_dir} is not named 'intermediates', and {cs_id} pins prediction "
            f"hashes whose universe sources are declared relative to the test-data root. "
            f"Point --output at <test-data-root>/intermediates."
        )
    sources = PINNED_UNIVERSE_SOURCES.get(cs_id)
    if not sources:
        raise ValueError(
            f"{cs_id} pins prediction hashes but declares no PINNED_UNIVERSE_SOURCES. "
            "Without one the pinned symbols need not be ones the notebooks can join to."
        )
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    if not src_db.exists():
        return
    pinned = _resolve_pinned_hashes(cs_id, src_db)
    src_pred_dir = CODE_CS_DIR / cs_id / "run_log" / "predictions"
    # 数据源缺失、模式无法读取或交集为空时，均抛出异常。
    universe = _pinned_prediction_universe(
        src_pred_dir, list(pinned), [intermediates_dir.parent / rel for rel in sources]
    )
    identity_sql = (
        "SELECT tr.family, tr.label, tr.config_name, ps.split "
        "FROM training_runs tr JOIN prediction_sets ps "
        "ON tr.training_hash = ps.training_hash WHERE ps.prediction_hash = ?"
    )
    import polars as pl

    dst_pred_dir = intermediates_dir / cs_id / "run_log" / "predictions"
    src = sqlite3.connect(str(src_db))
    keys: list[set] = []
    try:
        for prediction_hash, expected_identity in pinned.items():
            got = src.execute(identity_sql, (prediction_hash,)).fetchone()
            if got != expected_identity:
                raise RuntimeError(
                    f"{cs_id}: the production registry resolves {prediction_hash} to {got}, "
                    f"not the declared {expected_identity}."
                )
            artifact = src_pred_dir / prediction_hash / "predictions.parquet"
            if not artifact.exists():
                raise FileNotFoundError(
                    f"{cs_id}: pinned prediction set {prediction_hash} has a registry row "
                    f"but no artifact at {artifact}"
                )
            # resolve() 可以解析尚不存在的路径，因此无须创建任何内容就能拒绝目标。如果 `predictions/` 是指向正式目录树的符号链接，若无这一步，保护触发前就可能在正式目录中创建哈希子目录。
            resolved = (dst_pred_dir / prediction_hash).resolve()
            if any(part.name == "case_studies" for part in (resolved, *resolved.parents)):
                raise ValueError(
                    f"{cs_id}: {dst_pred_dir / prediction_hash} resolves to {resolved}, "
                    f"inside a case_studies tree. Refusing to write a production artifact."
                )
            # 结果列有意随键一起传递。只比较键，会让两个流在相同（证券、时间戳）上携带不同的 `actual`，可能是不同标签，也可能是同一标签的不同版本。即使所有广度和键检查都通过，下游笔记本却会按不同结果评估模型误差和已实现收益。前面的标识断言已经将每个哈希绑定到声明标签，因此当前不会发生分歧；但固定集本身是数据，将来加入的哈希未必共享标签，所以这里仍要检查。
            schema = pl.read_parquet_schema(artifact)
            if PREDICTION_TARGET_COLUMN not in schema:
                raise ValueError(
                    f"{cs_id}: pinned artifact {prediction_hash} has no "
                    f"'{PREDICTION_TARGET_COLUMN}' column, so the outcome the notebooks "
                    f"score against cannot be checked for agreement with the other "
                    f"pinned streams."
                )
            frame = pl.read_parquet(
                artifact, columns=["symbol", "timestamp", PREDICTION_TARGET_COLUMN]
            ).filter(pl.col("symbol").is_in(universe))
            null_targets = frame[PREDICTION_TARGET_COLUMN].null_count()
            if null_targets:
                raise ValueError(
                    f"{cs_id}: pinned artifact {prediction_hash} has {null_targets} null "
                    f"'{PREDICTION_TARGET_COLUMN}' values inside the shared universe. A null "
                    f"outcome drops silently out of every comparison that reaches it."
                )
            keys.append(set(map(tuple, frame.unique().rows())))
    finally:
        src.close()

    # 共用一组证券并不意味着每天的横截面相同：两个预测流可以在同一日期含有不同证券，仍然通过全部广度检查。这样计算该日漂移统计和模型推出后的收益时，使用的资产就会不同。
    if any(k != keys[0] for k in keys[1:]):
        raise ValueError(
            f"{cs_id}: the pinned artifacts do not agree on their "
            f"(symbol, timestamp, {PREDICTION_TARGET_COLUMN}) rows, so the notebooks "
            f"comparing them would score different cross-sections, or the same "
            f"cross-section against different outcomes."
        )


def main() -> int:
    # 在下文根据 --source 重新绑定。所有读取源根目录的逻辑都把它作为模块全局变量使用，改成沿九个调用位置逐级传递，在本处没有收益。
    global CODE_CS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INTERMEDIATES_DIR,
        help=(
            "Fixture intermediates root to write (the test-data repo's "
            "intermediates/ directory). Default: ~/ml4t/test-data/intermediates"
        ),
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=CODE_CS_DIR,
        help=(
            "Root holding each case study's run_log to sample FROM. Default: this repo's "
            "case_studies/, which in a --case-study worktree is a symlink to the canonical "
            "store. Pass ~/ml4t/artifacts/case_studies to read the canonical store directly. "
            "A plain worktree can hold a real run_log left behind by an earlier layout, and "
            "it shadows the canonical one silently: on 2026-09-01 ~/ml4t/public/case_studies/"
            "etfs/run_log was a 2026-07-24 snapshot with 759 backtests against the store's "
            "3313, so every fixture sampled from that checkout carried a six-week-old etfs."
        ),
    )
    parser.add_argument(
        "--case-study",
        action="append",
        choices=CASE_STUDY_IDS,
        dest="case_studies",
        help=(
            "Sample only this case study; repeatable. Default: all of them. A worktree "
            "symlinks the run_log of the case study it is working and no other, so the "
            "whole-repo default is not reachable from one, and a case study whose sweeps "
            "just re-ran is the unit that needs refreshing anyway."
        ),
    )
    args = parser.parse_args()
    CODE_CS_DIR = args.source.expanduser().resolve()
    intermediates_dir = args.output.expanduser().resolve()
    case_study_ids = args.case_studies or CASE_STUDY_IDS

    if reason := rejected_output_root(intermediates_dir):
        parser.error(
            f"--output is not usable: {reason}. Point it at the test-data repo's "
            "intermediates/ directory."
        )

    # sample_registry() 会解除各目标登记库的链接并重新创建，us_equities_panel 的采样排在最后。如果循环中发生异常，此前的多个登记库会是新版本，对应预测产物却还停在旧版本。因此，凡是仅凭源文件就能确定的事情，都在此检查：目录布局、声明、模式、证券池交集、生产标识以及产物。
    missing = [
        cs_id
        for cs_id in case_study_ids
        if not (CODE_CS_DIR / cs_id / "run_log" / "registry.db").exists()
    ]
    if missing:
        parser.error(
            f"No production registry.db for {', '.join(missing)} under {CODE_CS_DIR}. "
            f"Sampling the rest would refresh those fixtures and leave these at the previous "
            f"vintage, which is the mixed state the run is meant to avoid."
        )
    for cs_id in case_study_ids:
        try:
            preflight_pinned_predictions(cs_id, intermediates_dir)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))

    # 显示文字：正从 `{CODE_CS_DIR}` 对各登记库采样
    print(f"Sampling registries from {CODE_CS_DIR}")
    # 按案例打印完全解析后的路径，因为仅从根目录看不出这里要防范的遮蔽问题：指向其他位置的 run_log 符号链接，与旧目录布局遗留的实际目录，从根部看起来相同，最终解析到的登记库却不同。
    for cs_id in case_study_ids:
        src = (CODE_CS_DIR / cs_id / "run_log" / "registry.db").resolve()
        print(f"  {cs_id:32s} {src}")
    # 显示文字：正在写入 `{intermediates_dir}`
    print(f"Writing to {intermediates_dir}")
    # 显示文字：每个“标签 × 模型族 × 阶段”组合按排名取前 `{TOP_N_PER_GROUP}` 个回测，另加所有留出期回测
    print(f"Top {TOP_N_PER_GROUP} backtests per (label × family × stage) + all holdout\n")

    total_size = 0
    not_refreshed: list[str] = []
    for cs_id in case_study_ids:
        print(f"--- {cs_id} ---")
        stats = sample_registry(cs_id, intermediates_dir)
        if stats["status"] != "OK":
            print(f"  {stats['status']}: {stats.get('reason', '')}")
            not_refreshed.append(cs_id)
            continue
        stats.update(ensure_pinned_predictions(cs_id, intermediates_dir))
        if stats.get("pinned"):
            # 决定按排名建仓的组合是否退化，要看每个日期的证券数。此处报告的是产物内所有日期中的全局最小值，包括笔记本根本不评估、数据较稀疏的早期年份。解读时应参照消费该产物的笔记本实际采用的时间窗口。
            # 显示文字：`{'pinned predictions':30s}` `{stats['pinned']:>6}`（已写入 `{stats['pinned_artifacts']}` 份产物，含 `{stats['pinned_symbols']}` 只证券，每日最少 `{stats['pinned_min_symbols_per_date']}` 只）
            print(
                f"  {'pinned predictions':30s} {stats['pinned']:>6} "
                f"({stats['pinned_artifacts']} artifact(s) written, "
                f"{stats['pinned_symbols']} symbols, "
                f"min {stats['pinned_min_symbols_per_date']} per date)"
            )
        for table in [
            "training_runs",
            "prediction_sets",
            "prediction_metrics",
            "fold_metrics",
            "backtest_runs",
            "backtest_metrics",
            "backtest_fold_metrics",
            "cohort_metrics",
            "backtest_paired_metrics",
            "causal_runs",
        ]:
            print(f"  {table:30s} {stats.get(table, 0):>6}")
        print(f"  {'backtest artifact dirs':30s} {stats.get('backtest_artifact_dirs', 0):>6}")
        print(f"  {'fixture rows restored':30s} {stats.get('fixture_rows_restored', 0):>6}")
        print(f"  {'file size (KB)':30s} {stats['file_size_kb']:>6}")
        missing_dir = stats.get("backtest_artifacts_missing_dir", 0)
        missing_returns = stats.get("backtest_artifacts_missing_returns", 0)
        if missing_dir or missing_returns:
            # 显示文字：警告：采样中有 `{missing_dir}` 个哈希缺少源产物目录，另有 `{missing_returns}` 个缺少 daily_returns.parquet；若笔记本选到其中之一，会在读取时失败，采样阶段不会失败
            print(
                f"  WARNING: {missing_dir} sampled hashes have no source artifact dir, "
                f"{missing_returns} have no daily_returns.parquet - a notebook that "
                f"selects one of them fails on the read, not on the sample"
            )
        total_size += stats["file_size_kb"]

    # 显示文字：登记库总大小：`{total_size}` KB（`{total_size / 1024:.1f}` MB）
    print(f"\nTotal registry size: {total_size} KB ({total_size / 1024:.1f} MB)")

    if not_refreshed:
        # 跳过某个案例会留下目标目录原有的登记库。如果此时以状态码 0 退出，就会虚报一次实际未发生的刷新，随后只做回放的笔记本读到的仍是旧版本。
        # 显示文字：错误：共 `{len(case_study_ids)}` 个登记库，有 `{len(not_refreshed)}` 个未刷新，分别为 `{', '.join(not_refreshed)}`。在 `{CODE_CS_DIR}` 下找不到它们的生产 registry.db；夹具保留本次运行前的内容。
        print(
            f"\nERROR: {len(not_refreshed)} of {len(case_study_ids)} registries were not "
            f"refreshed: {', '.join(not_refreshed)}. Their production registry.db is missing "
            f"under {CODE_CS_DIR}; the fixture keeps whatever it held before this run."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
