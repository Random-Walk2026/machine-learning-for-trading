# 中文说明
# 让测试夹具的 ``run_log`` 准确记录夹具实际包含的内容。
#
# CI 测试夹具的注册库完整复制自生产环境，而配套产物只取了子样本，
# 因此注册库中锁定的部分文件从未包含在夹具中。本模块提供的操作
# 可使夹具注册库重新与自身的目录树一致。调用方有两个：
# :mod:`tests.generate_intermediates` 在注册前清理过期记录，
# ``tests/reconcile_fixture_registry.py`` 则校正已经提交的夹具。
#
# ``generate_intermediates.py`` 会导入本模块，而且无需 pytest 即可独立运行，
# 因此本模块中的任何代码都不得从 ``conftest`` 或 pytest 导入内容。
"""Keep a fixture's ``run_log`` describing what the fixture actually ships.

The CI fixture registries were copied whole from production while the artifacts beside
them were subsampled, so they pin files the fixture has never held. This module holds the
operations that put a fixture registry back into agreement with its own tree; the callers
are :mod:`tests.generate_intermediates`, which prunes before it registers, and
``tests/reconcile_fixture_registry.py``, which reconciles a fixture already committed.

Imported by ``generate_intermediates.py``, which runs standalone without pytest, so
nothing here may import from ``conftest`` or from pytest.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from collections.abc import Iterable
from pathlib import Path

# : 案例研究下的这些目录存放 Parquet 文件，训练运行通过整个文件的 sha256 锁定它们。
# : ``utils.modeling`` 构建 ``input_data_spec.artifacts`` 时只使用以下产物：
# : ``financial`` 和 ``model_based`` 来自 ``features/``，``label`` 和 ``eval_label``
# : 来自 ``labels/``。
PINNED_ARTIFACT_DIRS = ("features", "labels")

# : 所有依赖训练运行的表，按必须执行的删除顺序排列，以免某条语句先删掉另一条语句
# : 定位待删行时仍需要的记录。每个条目的形式为
# : ``(table, column, key)``，其中 *key* 指明该列要与哪个哈希集合匹配：
# : ``training``、``prediction`` 或 ``backtest``。
_CASCADE: tuple[tuple[str, str, str], ...] = (
    ("backtest_paired_metrics", "challenger_hash", "backtest"),
    ("backtest_paired_metrics", "benchmark_hash", "backtest"),
    ("cohort_metrics", "leader_hash", "backtest"),
    ("backtest_fold_metrics", "backtest_hash", "backtest"),
    ("backtest_metrics", "backtest_hash", "backtest"),
    ("backtest_runs", "backtest_hash", "backtest"),
    ("fold_metrics", "prediction_hash", "prediction"),
    ("prediction_metrics", "prediction_hash", "prediction"),
    ("prediction_coverage", "prediction_hash", "prediction"),
    ("official_population_members", "member_hash", "prediction"),
    ("candidate_set_members", "member_hash", "prediction"),
    ("holdout_staging", "holdout_prediction_hash", "prediction"),
    ("holdout_evaluations", "holdout_prediction_hash", "prediction"),
    ("prediction_sets", "prediction_hash", "prediction"),
    ("candidate_fold_completions", "training_hash", "training"),
    ("holdout_staging", "holdout_training_hash", "training"),
    ("holdout_evaluations", "holdout_training_hash", "training"),
    ("training_runs", "training_hash", "training"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shipped_artifact_shas(case_dir: Path) -> dict[str, str]:
    # 中文说明
    # 将此案例研究下夹具所含文件的每个 sha256 映射到对应文件。
    #
    # 这里特意用摘要而非产物名称作键。训练运行将
    # ``label`` 锁定到 ``labels/<its own label>.parquet``，将 ``financial`` 锁定到
    # ``features/financial.parquet``。如果按名称查找锁定的文件，就得在这里再实现一遍
    # 这套映射，原映射一变，这里的实现就会过时。本模块只关心一个更具体、
    # 与名称无关的问题：夹具中是否包含这次运行拟合时所用的字节数据？
    """Every sha256 the fixture ships under this case study, to the file carrying it.

    Keyed by digest rather than by artifact name on purpose. A training run pins
    ``label`` to ``labels/<its own label>.parquet`` and ``financial`` to
    ``features/financial.parquet``, so resolving a pin by name means reproducing that
    mapping here and going stale the day it changes. The question this module asks is
    narrower and name-free: does the fixture hold the bytes this run was fitted on.
    """
    shas: dict[str, str] = {}
    for subdir in PINNED_ARTIFACT_DIRS:
        for parquet in sorted((case_dir / subdir).glob("*.parquet")):
            shas[sha256_file(parquet)] = f"{subdir}/{parquet.name}"
    return shas


def pinned_input_shas(spec_json: str | dict | None) -> dict[str, str]:
    # 中文说明
    # 训练运行的规格中锁定的 ``{artifact name: sha256}``，哈希值采用不带前缀的十六进制表示。
    #
    # 这里直接调用 ``case_studies.utils.registry.registration._input_artifact_shas``，
    # 不再重复实现其逻辑。以前两处各有一份实现，后来校验逻辑增加了对
    # ``deep_learning`` 和 ``latent_factors`` 结构的支持，两份实现都得随之扩展。
    # 如果每次修改原实现都得同步修改副本，
    # 两者终究会失去同步。本模块不得从
    # ``conftest`` 或 pytest 导入内容，因为 ``generate_intermediates.py`` 会独立运行本模块。
    # ``registration`` 不属于这两者，将导入放在函数内部，只是为了让从不执行清理的调用方
    # 能以较小的开销导入本模块。
    #
    # ``files`` 结构所需的前缀剥离现在也在那里完成。由于共用同一实现，这里返回的值
    # 必然就是数据版本校验所用的比对值，无需靠两处实现保持一致。
    """The ``{artifact name: sha256}`` a training run's spec pins, hex and unprefixed.

    Delegates to ``case_studies.utils.registry.registration._input_artifact_shas`` rather
    than restating it. It used to restate it, and the two then had to be widened together
    when the guard learned the ``deep_learning`` and ``latent_factors`` shapes;
    a mirror that has to be edited in step with its subject is
    a mirror that will eventually not be. What this module must not do is import from
    ``conftest`` or pytest - ``generate_intermediates.py`` runs it standalone - and
    ``registration`` is neither, so the import is inside the function only to keep module
    import cheap for a caller that never prunes.

    The prefix stripping the ``files`` shape needs now happens there, so this is exactly
    what the vintage guard compares against, by construction rather than by agreement.
    """
    from case_studies.utils.registry.registration import _input_artifact_shas

    return _input_artifact_shas(spec_json)


def stale_training_runs(db: sqlite3.Connection, case_dir: Path) -> dict[str, dict[str, str]]:
    # 中文说明
    # 找出拟合时使用了本夹具未包含的输入产物的训练运行。
    #
    # 针对缺失的锁定产物返回 ``{training_hash: {artifact name: pinned sha}}``，
    # 这样调用方就能指出每条记录需要哪个文件，而不只是报告
    # 删除了多少条记录。
    """Training runs fitted on input artifacts this fixture does not ship.

    Returns ``{training_hash: {artifact name: pinned sha}}`` for the pins that are
    absent, so a caller can say which file each row wanted rather than only how many
    rows it dropped.
    """
    shipped = set(shipped_artifact_shas(case_dir))
    stale: dict[str, dict[str, str]] = {}
    for training_hash, spec_json in db.execute(
        "SELECT training_hash, spec_json FROM training_runs"
    ):
        absent = {
            name: sha for name, sha in pinned_input_shas(spec_json).items() if sha not in shipped
        }
        if absent:
            stale[str(training_hash)] = absent
    return stale


def _existing_tables(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _in_batches(values: Iterable[str], size: int = 500):
    batch: list[str] = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def delete_training_runs(db: sqlite3.Connection, training_hashes: set[str]) -> dict[str, int]:
    # 中文说明
    # 删除这些训练运行及其所有依赖记录。
    #
    # 除非连接显式启用外键约束，否则 SQLite 不会执行数据库模式中定义的外键约束。
    # 因此，如果只删除 ``training_runs`` 中的记录，预测集、指标和回测
    # 仍会指向已经不存在的行，下游会认为注册库已损坏，而不是经过了清理。
    # :data:`_CASCADE` 明确列出了级联删除操作，执行时
    # 先删除叶节点。
    """Remove these training runs and everything that hangs off them.

    SQLite does not enforce the schema's foreign keys unless the connection asks it to,
    so deleting ``training_runs`` alone leaves prediction sets, metrics and backtests
    pointing at a row that is gone - which reads downstream as a corrupt registry rather
    than a pruned one. The cascade is spelled out in :data:`_CASCADE` and applied leaf
    first.
    """
    if not training_hashes:
        return {}
    tables = _existing_tables(db)
    prediction_hashes: set[str] = set()
    backtest_hashes: set[str] = set()
    for batch in _in_batches(training_hashes):
        marks = ",".join("?" * len(batch))
        prediction_hashes.update(
            str(row[0])
            for row in db.execute(
                f"SELECT prediction_hash FROM prediction_sets WHERE training_hash IN ({marks})",
                batch,
            )
        )
    if "backtest_runs" in tables:
        for batch in _in_batches(prediction_hashes):
            marks = ",".join("?" * len(batch))
            backtest_hashes.update(
                str(row[0])
                for row in db.execute(
                    f"SELECT backtest_hash FROM backtest_runs WHERE prediction_hash IN ({marks})",
                    batch,
                )
            )
    keys = {
        "training": training_hashes,
        "prediction": prediction_hashes,
        "backtest": backtest_hashes,
    }
    deleted: dict[str, int] = {}
    for table, column, key in _CASCADE:
        if table not in tables:
            continue
        hashes = keys[key]
        if not hashes:
            continue
        for batch in _in_batches(hashes):
            marks = ",".join("?" * len(batch))
            cursor = db.execute(f"DELETE FROM {table} WHERE {column} IN ({marks})", batch)
            deleted[table] = deleted.get(table, 0) + cursor.rowcount
    db.commit()
    return {table: count for table, count in deleted.items() if count}


def prune_stale_training_runs(case_dir: Path) -> dict:
    # 中文说明
    # 删除拟合时使用了本夹具已不再包含的产物的训练运行。
    #
    # 夹具生成器在进入首个注册阶段前立即调用此函数。
    # 此时阶段 01-05 已重写 ``features/`` 和 ``labels/``，所以锁定旧版数据的记录
    # 描述的是夹具已不再包含的总体。
    # ``register_training_run`` 中的数据版本校验会阻止即将开始的训练运行
    # 加入该总体。声明用新产物取代旧产物并不是绕过校验的正确做法：
    # 这会在记录中表明，夹具的子样本文件有意在同一个延续至今的总体内
    # 替换了生产文件，而这两个文件从未属于同一个
    # 总体。
    #
    # 返回清理摘要，列出每个表删除的行数，并举出一个被锁定产物的例子。
    # 如果案例研究尚无注册库，则返回 ``{}``。
    """Drop this fixture's training runs that were fitted on artifacts it no longer has.

    Called by the fixture generator immediately before its first registering stage. By
    then stages 01-05 have rewritten ``features/`` and ``labels/``, so a row pinning an
    older vintage is describing a population the fixture no longer holds - and the
    vintage guard in ``register_training_run`` refuses to let the run about to start
    join it. Declaring an artifact supersession is the wrong
    override: it would record that the fixture's reduced file deliberately replaces the
    production one inside one continuing population, and the two were never in the same
    population.

    Returns a summary with the rows dropped per table and one example of what was
    pinned, or ``{}`` when the case study has no registry yet.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    db = sqlite3.connect(str(db_path))
    try:
        stale = stale_training_runs(db, case_dir)
        deleted = delete_training_runs(db, set(stale)) if stale else {}
    finally:
        db.close()
    removed = remove_unaddressed_run_dirs(case_dir)
    if not stale:
        return {"training_runs_pruned": 0, "run_dirs_removed": removed}
    example_hash = sorted(stale)[0]
    return {
        "training_runs_pruned": len(stale),
        "deleted": deleted,
        "run_dirs_removed": removed,
        "example": {"training_hash": example_hash, "absent_pins": stale[example_hash]},
    }


# : 列出条目以注册库哈希值命名的各个 ``run_log`` 子目录，
# : 以及可定位这些条目的表和列。
_RUN_DIRS: tuple[tuple[str, str, str], ...] = (
    ("training", "training_runs", "training_hash"),
    ("predictions", "prediction_sets", "prediction_hash"),
    ("backtest", "backtest_runs", "backtest_hash"),
)


def unaddressed_run_dirs(case_dir: Path) -> dict[str, list[str]]:
    # 中文说明
    # 按子目录列出 ``run_log`` 中没有任何注册库记录引用的产物目录。
    #
    # 清理记录后，对应目录仍会保留。如果某个规格的哈希在磁盘上已经对应一个
    # 内容不同的 ``spec.json`` 文件，``register_training_run`` 就会拒绝注册该规格。
    # 因此，下次生成会在首个注册阶段因一个没有任何记录可引用的产物
    # 而中止。如果案例研究没有注册库，则返回 ``{}``。
    """The ``run_log`` artifact directories no registry row names, per subdirectory.

    A pruned row leaves its directory behind, and ``register_training_run`` refuses to
    register a spec whose hash already has a ``spec.json`` on disk with other contents,
    so the next generation stops at its first registering stage on an artifact nothing
    can reach. Returns ``{}`` when the case study has no registry.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _existing_tables(db)
        unaddressed: dict[str, list[str]] = {}
        for subdir, table, column in _RUN_DIRS:
            root = case_dir / "run_log" / subdir
            if not root.is_dir():
                continue
            named = (
                {str(row[0]) for row in db.execute(f"SELECT {column} FROM {table}")}
                if table in tables
                else set()
            )
            orphans = sorted(e.name for e in root.iterdir() if e.is_dir() and e.name not in named)
            if orphans:
                unaddressed[subdir] = orphans
        return unaddressed
    finally:
        db.close()


def remove_unaddressed_run_dirs(case_dir: Path) -> dict[str, int]:
    # 中文说明
    # 删除 :func:`unaddressed_run_dirs` 找到的目录，并按子目录返回删除数量。
    """Delete the directories :func:`unaddressed_run_dirs` finds; the count per subdir."""
    removed: dict[str, int] = {}
    for subdir, names in unaddressed_run_dirs(case_dir).items():
        for name in names:
            shutil.rmtree(case_dir / "run_log" / subdir / name)
        removed[subdir] = len(names)
    return removed


# : 与预测集关联的各个表。父表排在前面，确保重新插入时
# : 总是先写入外键引用的父记录，再写入子记录。
_PREDICTION_TABLES: tuple[tuple[str, str], ...] = (
    ("training_runs", "training_hash"),
    ("prediction_sets", "prediction_hash"),
    ("prediction_metrics", "prediction_hash"),
    ("prediction_coverage", "prediction_hash"),
    ("fold_metrics", "prediction_hash"),
)


def _table_columns(db: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]


def capture_backed_prediction_rows(db_path: Path, case_dir: Path) -> dict:
    # 中文说明
    # 描述本夹具实际包含的预测产物的注册库记录。
    #
    # 重新采样时会用生产数据重写注册库，而 ``run_log/predictions/`` 保持原样，
    # 因此生成过程中写入的每个产物都会失去引用它的记录：etfs 下有 6 个这样的目录，
    # fx_pairs 下有 10 个，sp500_equity_option_analytics 下有 39 个，之后都无法再通过注册库
    # 定位。在重写前保存这些记录，再在重写后将其恢复，
    # 就能继续通过注册库找到夹具自身的产物。
    #
    # 返回 ``{table: (columns, rows)}``，尚无注册库时返回空字典。
    """The registry rows describing prediction artifacts this fixture actually ships.

    A re-sample rewrites the registry from production and leaves ``run_log/predictions/``
    alone, so every artifact a generation wrote loses the row that named it: 6 directories
    on etfs, 10 on fx_pairs, 39 on sp500_equity_option_analytics, all addressable by
    nothing afterwards. Captured before the rewrite and put
    back after, these rows keep the fixture's own artifacts reachable.

    Returns ``{table: (columns, rows)}``, empty when there is no registry yet.
    """
    if not db_path.is_file():
        return {}
    shipped = (
        {entry.name for entry in (case_dir / "run_log" / "predictions").iterdir() if entry.is_dir()}
        if (case_dir / "run_log" / "predictions").is_dir()
        else set()
    )
    if not shipped:
        return {}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _existing_tables(db)
        if "prediction_sets" not in tables:
            return {}
        prediction_hashes: set[str] = set()
        training_hashes: set[str] = set()
        for batch in _in_batches(sorted(shipped)):
            marks = ",".join("?" * len(batch))
            for prediction_hash, training_hash in db.execute(
                "SELECT prediction_hash, training_hash FROM prediction_sets "
                f"WHERE prediction_hash IN ({marks})",
                batch,
            ):
                prediction_hashes.add(str(prediction_hash))
                training_hashes.add(str(training_hash))
        if not prediction_hashes:
            return {}
        keys = {"training_hash": training_hashes, "prediction_hash": prediction_hashes}
        captured: dict = {}
        for table, column in _PREDICTION_TABLES:
            if table not in tables:
                continue
            columns = _table_columns(db, table)
            rows: list[tuple] = []
            for batch in _in_batches(sorted(keys[column])):
                marks = ",".join("?" * len(batch))
                rows.extend(db.execute(f"SELECT * FROM {table} WHERE {column} IN ({marks})", batch))
            if rows:
                captured[table] = (columns, rows, column, sorted(keys[column]))
        return captured
    finally:
        db.close()


def restore_backed_prediction_rows(db_path: Path, captured: dict) -> dict[str, int]:
    # 中文说明
    # 恢复先前保存的记录，替换重建后的注册库中所有对应记录。
    #
    # 遇到已有记录时应替换而非忽略：如果生产环境也有相同的哈希，其指标描述的是
    # 生产产物，而夹具包含的文件是子样本。
    # 引用夹具所含产物的记录必须反映针对该产物测得的结果。
    """Put captured rows back, replacing whatever the rebuilt registry holds for them.

    Replace rather than ignore: where production also carries the hash, its metrics
    describe the production artifact, and the file the fixture ships is the subsample.
    The row that names a shipped artifact has to be the one measured against it.
    """
    if not captured or not db_path.is_file():
        return {}
    db = sqlite3.connect(str(db_path))
    restored: dict[str, int] = {}
    try:
        tables = _existing_tables(db)
        for table, _ in _PREDICTION_TABLES:
            if table not in captured or table not in tables:
                continue
            columns, rows, key_column, keys = captured[table]
            present = set(_table_columns(db, table))
            shared = [name for name in columns if name in present]
            if not shared:
                continue
            for batch in _in_batches(keys):
                marks = ",".join("?" * len(batch))
                db.execute(f"DELETE FROM {table} WHERE {key_column} IN ({marks})", batch)
            index = {name: position for position, name in enumerate(columns)}
            quoted = ",".join(f'"{name}"' for name in shared)
            marks = ",".join("?" * len(shared))
            db.executemany(
                f"INSERT INTO {table} ({quoted}) VALUES ({marks})",
                [tuple(row[index[name]] for name in shared) for row in rows],
            )
            restored[table] = len(rows)
        db.commit()
    finally:
        db.close()
    return restored


# : 夹具所用的两种命名约定中，存放实际结果的列名。
TARGET_COLUMNS = ("actual", "y_true")
ENTITY_COLUMNS = ("symbol", "product")


def panel_signature(frame, entity: str) -> tuple:
    # 中文说明
    # 判定两个预测产物是否属于同一横截面的依据。
    #
    # 判断依据是行数、实体和时间戳。评分由各自的预测过程产生，本就不同，因此不参与判断。
    # 目标值也不参与判断，调用方随后才会检查它们是否一致。标识符
    # 会转换为字符串，因为这里只需比较它们是否相等，而且对含有空值的列调用
    # ``sorted()`` 会引发异常。
    """What makes two prediction artifacts the same cross-section.

    Height, entities and timestamps - not the scores, which differ by construction, and
    not the target, which is what a caller then checks agrees. Identifiers are
    stringified because they are only ever compared for equality and a column carrying
    nulls raises in ``sorted()``.
    """
    return (
        frame.height,
        tuple(sorted(map(str, frame[entity].unique().to_list()))),
        tuple(map(str, frame["timestamp"].unique().sort().to_list())),
    )


def choose_reference_panel(by_signature: dict, hash_of=lambda entry: entry[0]) -> tuple:
    # 中文说明
    # 为 ``(split, label)`` 组生成数据所用的面板：优先选产物最多的面板，其次选行数最多的面板。
    #
    # 若仍并列，则选哈希值最小的面板，确保每次重新生成时
    # 都会选中同一个面板。``tests/fixtures/seed_results.py`` 在该面板上生成合成预测集，
    # 这样它们不仅能彼此连接，还能与复制来的产物连接。
    # 因此，这套规则只实现一次，两个调用方共用同一实现。
    #
    # *by_signature* 将 :func:`panel_signature` 返回的签名映射到对应条目。*hash_of* 从单个条目中
    # 读取预测哈希，因为两个调用方分别用元组和映射表示条目。
    # 返回选中的 ``(signature, entries)`` 对。
    """The panel a ``(split, label)`` group is seeded onto: most artifacts, then largest.

    Ties break on the lowest hash so the choice comes out the same on every
    regeneration. ``tests/fixtures/seed_results.py`` seeds its synthetic sets onto this
    panel, which is what makes them joinable with the copied artifacts rather than only
    with each other - so the rule has one implementation and both callers read it.

    *by_signature* maps a :func:`panel_signature` to its entries; *hash_of* reads the
    prediction hash out of one, because the two callers carry an entry as a tuple and as
    a mapping. Returns the winning ``(signature, entries)`` pair.
    """
    return min(
        by_signature.items(),
        key=lambda item: (-len(item[1]), -item[0][0], hash_of(item[1][0])),
    )


def prediction_panels(case_dir: Path) -> dict:
    # 中文说明
    # 按 ``(split, label)`` 列出夹具中各组包含的不同横截面。
    #
    # ``us_equities_panel`` 的 ``(validation, fwd_ret_1d)`` 组有两个横截面：四个 ``gbm`` 产物
    # 覆盖 8 个标的，以 ``Float32`` 存储目标值；三个 ``linear`` 产物覆盖 56 个标的，
    # 以 ``Float64`` 存储目标值。在 16,744 个键中，两个横截面共有 5,212 个键，
    # 这些键上的实际目标值相差 2.6e-08。这个差值与配对拒绝阈值 1e-10 之比为 260x，
    # 该阈值由 ``14_latent_factors/09_case_study_insights::paired_daily_ic`` 使用。
    # 笔记本最终使用哪个面板取决于注册库中的指标，
    # 所以这里返回各面板及其差异，不作判定。
    #
    # 返回 ``{(split, label): {"panels": [...], "cross_panel_target_gap": float|None}}``，
    # 其中每个面板都包含其哈希值、实体数量、目标值的数据类型和一个数据帧。
    """Per ``(split, label)``, the distinct cross-sections this fixture ships for it.

    ``us_equities_panel`` ``(validation, fwd_ret_1d)`` ships two: four ``gbm`` artifacts
    over 8 symbols storing the target as ``Float32``, and three ``linear`` ones over 56
    storing it as ``Float64``. They share 5,212 of 16,744 keys and disagree on the
    realized target by 2.6e-08 there, which is 260x the 1e-10 that
    ``14_latent_factors/09_case_study_insights::paired_daily_ic`` rejects a pair at.
    Which one a notebook lands on is decided by registry
    metrics, so this returns the panels and what separates them rather than a verdict.

    Returns ``{(split, label): {"panels": [...], "cross_panel_target_gap": float|None}}``
    where each panel carries its hashes, entity count, target dtype and a frame.
    """
    import polars as pl

    db_path = case_dir / "run_log" / "registry.db"
    predictions = case_dir / "run_log" / "predictions"
    if not db_path.is_file() or not predictions.is_dir():
        return {}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT ps.prediction_hash, ps.split, tr.label, tr.family FROM prediction_sets ps "
            "JOIN training_runs tr ON tr.training_hash = ps.training_hash"
        ).fetchall()
    finally:
        db.close()

    groups: dict = {}
    for prediction_hash, split, label, family in rows:
        parquet = predictions / str(prediction_hash) / "predictions.parquet"
        if parquet.is_file():
            groups.setdefault((split, label), []).append((str(prediction_hash), family, parquet))

    result: dict = {}
    for key, members in sorted(groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        by_signature: dict = {}
        for prediction_hash, family, parquet in sorted(members):
            frame = pl.read_parquet(parquet)
            entity = next((name for name in ENTITY_COLUMNS if name in frame.columns), None)
            target = next((name for name in TARGET_COLUMNS if name in frame.columns), None)
            if entity is None or target is None or "timestamp" not in frame.columns:
                continue
            keyed = frame.select([entity, "timestamp", target]).rename(
                {entity: "entity", target: "target"}
            )
            by_signature.setdefault(panel_signature(frame, entity), []).append(
                {
                    "prediction_hash": prediction_hash,
                    "family": family,
                    "entities": frame[entity].n_unique(),
                    "target_dtype": str(frame.schema[target]),
                    "frame": keyed,
                }
            )
        if not by_signature:
            continue
        reference_signature, _ = choose_reference_panel(
            by_signature, hash_of=lambda entry: entry["prediction_hash"]
        )
        panels = []
        for signature, entries in by_signature.items():
            panels.append(
                {
                    "hashes": [entry["prediction_hash"] for entry in entries],
                    "families": sorted({entry["family"] for entry in entries}),
                    "entities": entries[0]["entities"],
                    "target_dtypes": sorted({entry["target_dtype"] for entry in entries}),
                    "is_reference": signature == reference_signature,
                    "entries": entries,
                }
            )
        result[key] = {"panels": panels, "cross_panel_target_gap": _cross_panel_gap(panels)}
    return result


def _cross_panel_gap(panels: list) -> float | None:
    # 中文说明
    # 两个面板在共有键上的目标值最大绝对差。
    """The largest target disagreement between two panels, over the keys they share."""
    import itertools

    import polars as pl

    worst: float | None = None
    for left, right in itertools.combinations(panels, 2):
        a = left["entries"][0]["frame"].with_columns(
            pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone(None)
        )
        b = right["entries"][0]["frame"].with_columns(
            pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone(None)
        )
        joined = a.join(b, on=["entity", "timestamp"], how="inner")
        if joined.is_empty():
            continue
        gap = float(
            (joined["target"].cast(pl.Float64) - joined["target_right"].cast(pl.Float64))
            .abs()
            .max()
        )
        worst = gap if worst is None else max(worst, gap)
    return worst


def within_panel_target_gap(panel: dict) -> float:
    # 中文说明
    # 同一横截面内各产物之间的目标值最大绝对差。
    #
    # 唯一可接受的值是零。这些产物具有相同的键，因此差值非零意味着，
    # 即使覆盖广度和键的检查全部通过，其中两个产物的评分依据
    # 仍是不同的实际结果。
    """The largest target disagreement between artifacts of one cross-section.

    Zero is the only acceptable value: these artifacts carry the same keys, so a
    non-zero gap means two of them are scored against different outcomes while every
    breadth and key check passes.
    """
    import polars as pl

    entries = panel["entries"]
    worst = 0.0
    for other in entries[1:]:
        joined = entries[0]["frame"].join(other["frame"], on=["entity", "timestamp"], how="inner")
        if joined.is_empty():
            continue
        worst = max(
            worst,
            float(
                (joined["target"].cast(pl.Float64) - joined["target_right"].cast(pl.Float64))
                .abs()
                .max()
            ),
        )
    return worst


def unbacktested_populations(case_dir: Path) -> list[dict]:
    # 中文说明
    # 本夹具中所有成员均无信号回测的总体。
    #
    # 总体限定了 `14_backtest` 的排名范围：有生效的总体时，笔记本通过
    # `explorer.best(stage="signal", prediction_hashes=members)` 读取结果；没有总体时，读取结果
    # 则不限定范围。因此，如果夹具发布了总体，却没有为其成员提供回测，这次读取
    # 就会返回空数据帧。在公开的 #849 之前，对这个空数据帧执行的首个运算就是除法。
    # 问题当时就是这样出现的：一次阶段 08 的重新生成基于 30 个新预测集创建了两个
    # 总体，而夹具中的所有回测引用的都是两周前的预测，
    # 于是下一次 CI 运行发生了除零错误。
    #
    # 生成过程无法避免这种情况：模型阶段会声明总体，但回测从阶段 14 才开始，
    # `--through-stage 8` 根本不会运行到这些阶段。因此，生成过程应当报告
    # 夹具在生成结束时处于这种状态，而不能等到下一次 CI 运行
    # 才发现。
    """Populations in this fixture whose members carry no signal backtest.

    A population scopes what `14_backtest` ranks: with one in force the notebook reads
    `explorer.best(stage="signal", prediction_hashes=members)`, and with none it reads
    unscoped. So a fixture that publishes a population and no backtests for its members
    gives that read nothing, and before public #849 the first thing to touch the empty
    frame was a division. That is how it arrived: a stage-08 regeneration created two
    populations over 30 fresh prediction sets while every backtest in the fixture
    referenced predictions from two weeks earlier, and the next CI run divided by zero.

    Generation cannot avoid it - the model stages declare a population and the backtest
    stages are numbers 14 and up, which `--through-stage 8` never reaches - so what a
    generation owes is to say it left the fixture in that state rather than to let the
    next CI run discover it.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return []
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _existing_tables(db)
        if not {"official_populations", "official_population_members"} <= tables:
            return []
        rows = db.execute(
            "SELECT p.population_hash, p.name, COUNT(m.member_hash) FROM official_populations p "
            "LEFT JOIN official_population_members m ON m.population_hash = p.population_hash "
            "GROUP BY p.population_hash, p.name"
        ).fetchall()
        unbacked = []
        for population_hash, name, members in rows:
            if not members:
                continue
            backtested = 0
            if "backtest_runs" in tables:
                backtested = db.execute(
                    "SELECT COUNT(DISTINCT m.member_hash) FROM official_population_members m "
                    "JOIN backtest_runs b ON b.prediction_hash = m.member_hash "
                    "WHERE m.population_hash = ? AND b.stage = 'signal'",
                    (population_hash,),
                ).fetchone()[0]
            if not backtested:
                unbacked.append(
                    {"name": name, "population_hash": population_hash, "members": members}
                )
        return unbacked
    finally:
        db.close()
