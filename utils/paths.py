# 中文说明
# 管理 ML4T 笔记本使用的章节路径和数据路径。
#
# 本模块提供：
# 1. CHAPTERS - 章节编号到目录名的权威映射表
# 2. get_chapter_dir() - 以类型安全的方式获取章节路径
# 3. get_case_study_dir() - 集中存放案例研究产物的目录
# 4. get_output_dir() - 各章自己的输出目录（用于非案例研究数据）
# 5. CH01-CH27 - 可直接使用的章节路径常量
#
# 命名约定：
# - 数据集 ID：etf, crypto, futures, fx, equities_us, equities_nasdaq100, options_sp500
# - 策略 ID：etfs, crypto_perps_funding, cme_futures, fx_pairs, us_equities_panel,
#                 nasdaq100_microstructure, sp500_equity_option_analytics, sp500_options,
#                 us_firm_characteristics
#
# 用法：
#     from utils.paths import get_case_study_dir
#
#     # 在第 7 章写入特征
#     CASE_DIR = get_case_study_dir("etfs")
#     features.write_parquet(CASE_DIR / "features" / "features.parquet")
#
#     # 在第 9 章读取特征
#     CASE_DIR = get_case_study_dir("etfs")
#     features = pl.read_parquet(CASE_DIR / "features" / "features.parquet")
#     predictions.write_parquet(CASE_DIR / "models" / "linear" / "predictions.parquet")
#
#     # 各章自己的输出（基准测试、演示，不包括案例研究）
#     from utils.paths import get_output_dir
#     OUTPUT_DIR = get_output_dir(7, "benchmark_results")
"""Chapter and data path management for ML4T notebooks.

This module provides:
1. CHAPTERS - Canonical registry of chapter numbers to directory names
2. get_chapter_dir() - Type-safe chapter path access
3. get_case_study_dir() - Centralized case study artifact store
4. get_output_dir() - Chapter-local outputs (non-case-study data)
5. CH01-CH27 - Direct chapter path constants

Naming Convention:
- Dataset IDs: etf, crypto, futures, fx, equities_us, equities_nasdaq100, options_sp500
- Strategy IDs: etfs, crypto_perps_funding, cme_futures, fx_pairs, us_equities_panel,
                nasdaq100_microstructure, sp500_equity_option_analytics, sp500_options,
                us_firm_characteristics

Usage:
    from utils.paths import get_case_study_dir

    # Write features in Ch7
    CASE_DIR = get_case_study_dir("etfs")
    features.write_parquet(CASE_DIR / "features" / "features.parquet")

    # Read features in Ch9
    CASE_DIR = get_case_study_dir("etfs")
    features = pl.read_parquet(CASE_DIR / "features" / "features.parquet")
    predictions.write_parquet(CASE_DIR / "models" / "linear" / "predictions.parquet")

    # Chapter-local outputs (benchmarks, demonstrations - NOT case studies)
    from utils.paths import get_output_dir
    OUTPUT_DIR = get_output_dir(7, "benchmark_results")
"""

import os
from pathlib import Path

# =============================================================================
# 核心路径
# =============================================================================

REPO_ROOT = Path(__file__).parent.parent.resolve()

# 同一个根目录，但不解析符号链接。`--case-study` 工作树通过符号链接
# 接入占用空间较大的状态数据（`run_log/`、`features/`、`labels/`），因此，
# 仓库中经过这些链接之一的路径，解析后会指向仓库外的正式产物存储目录。
# 在解析任何路径之前，必须先尝试用原样给出的路径
# 计算相对路径。
_REPO_ROOT_AS_WRITTEN = Path(os.path.abspath(Path(__file__).parent.parent))

# =============================================================================
# 章节注册表（唯一权威来源）
# =============================================================================

CHAPTERS: dict[int, str] = {
    1: "01_process_is_edge",
    2: "02_financial_data_universe",
    3: "03_market_microstructure",
    4: "04_fundamental_alternative_data",
    5: "05_synthetic_data",
    6: "06_strategy_definition",
    7: "07_defining_the_learning_task",
    8: "08_financial_features",
    9: "09_model_based_features",
    10: "10_text_feature_engineering",
    11: "11_ml_pipeline",
    12: "12_gradient_boosting",
    13: "13_dl_time_series",
    14: "14_latent_factors",
    15: "15_causal_estimation",
    16: "16_strategy_simulation",
    17: "17_portfolio_construction",
    18: "18_transaction_costs",
    19: "19_risk_management",
    20: "20_strategy_synthesis",
    21: "21_rl_execution_hedging",
    22: "22_rag_financial_research",
    23: "23_knowledge_graphs",
    24: "24_autonomous_agents",
    25: "25_live_trading",
    26: "26_mlops_governance",
    27: "27_systematic_edge",
}

# 子章节（不纳入主章节序列）
SUB_CHAPTERS: dict[str, str] = {}

# 策略 ID（第 3 层命名）
# 于 2026-02-12 更新，以匹配 case_studies/ 的目录结构
STRATEGY_IDS = frozenset(
    {
        "etfs",
        "crypto_perps_funding",
        "nasdaq100_microstructure",
        "sp500_equity_option_analytics",
        "us_firm_characteristics",
        "fx_pairs",
        "cme_futures",
        "sp500_options",
        "us_equities_panel",
    }
)


# 阶段映射：章节编号 → case_studies/{strategy}/ 下的子目录
# 此映射供查阅，笔记本直接使用字符串字面量。
# 于 2026-02-25 按 27 章的编排更新（原第 16+21 章合并 → 第 20 章）
CHAPTER_STAGES: dict[int, str] = {
    6: "exploration",
    7: "labels",
    8: "features",
    9: "features",  # 时序特征
    10: "features/text",
    11: "models/linear",
    12: "models/gbm",
    13: "models/deep_learning",
    14: "models/latent_factors",
    15: "models/causal",
    16: "backtest/simulation",
    17: "backtest/portfolio",
    18: "backtest/costs",
    19: "backtest/risk",
    20: "synthesis",
}


# =============================================================================
# 章节路径函数
# =============================================================================


def display_path(path: Path | str) -> str:
    # 中文说明
    # 返回可跨机器使用、可安全展示给读者的路径，供笔记本输出使用。
    #
    # 在笔记本的 `print(...)` 语句中使用此函数，可确保提交的单元格输出
    # 不会包含特定机器上的绝对路径（例如 `/home/<user>/...`）。
    #
    # 即使通过符号链接访问仓库内的路径，显示的也仍是相对路径。
    # 这正是 `new-worktree.sh --case-study` 工作树的常见情况：
    # `run_log/`、`features/` 和 `labels/` 都是指向
    # `~/ml4t/artifacts/` 内部的链接。如果先解析链接，就会用错误的根目录
    # 计算相对路径，最终打印出产物存储目录的绝对路径。
    """Return a portable, reader-safe display path for notebook output.

    Use in `print(...)` statements inside notebooks so the committed cell
    output never bakes in machine-specific absolute paths (e.g. `/home/<user>/...`).

    A path inside the repository stays relative even when it is reached through a
    symlink, which is the normal state of a `new-worktree.sh --case-study`
    worktree: `run_log/`, `features/` and `labels/` are links into
    `~/ml4t/artifacts/`, so resolving first would relativize against the wrong
    root and print the absolute store path.
    """
    as_written = Path(os.path.abspath(path))
    resolved = as_written.resolve()

    for candidate in (as_written, resolved):
        for root in (_REPO_ROOT_AS_WRITTEN, REPO_ROOT):
            try:
                return str(candidate.relative_to(root))
            except ValueError:
                continue

    for variable in ("ML4T_CHAPTER_OUTPUT_DIR", "ML4T_OUTPUT_DIR", "ML4T_DATA_PATH"):
        configured_root = os.environ.get(variable)
        if not configured_root:
            continue
        configured = Path(configured_root).expanduser()
        for candidate in (as_written, resolved):
            for root in (Path(os.path.abspath(configured)), configured.resolve()):
                try:
                    relative = candidate.relative_to(root)
                except ValueError:
                    continue
                return str(Path(f"<{variable}>") / relative)
    return str(resolved)


def get_chapter_dir(chapter: int | str) -> Path:
    # 中文说明
    # 获取指定章节的目录路径。
    #
    # 参数：
    #     chapter: 章节编号（1-27）
    #
    # 返回值：
    #     章节目录的绝对路径
    #
    # 异常：
    #     ValueError: 章节编号无效时抛出
    #
    # 示例：
    #     >>> get_chapter_dir(7)
    #     ML4T_PATH / "code/07_feature_engineering"
    """Get the directory path for a chapter.

    Args:
        chapter: Chapter number (1-27)

    Returns:
        Absolute path to chapter directory

    Raises:
        ValueError: If chapter number is invalid

    Examples:
        >>> get_chapter_dir(7)
        ML4T_PATH / "code/07_feature_engineering"
    """
    if isinstance(chapter, int):
        if chapter not in CHAPTERS:
            raise ValueError(f"Invalid chapter number: {chapter}. Valid: 1-27")
        return REPO_ROOT / CHAPTERS[chapter]

    # 若为字符串，则查找对应的子章节
    if chapter in SUB_CHAPTERS:
        return REPO_ROOT / SUB_CHAPTERS[chapter]

    raise ValueError(
        f"Invalid chapter: {chapter!r}. "
        f"Use integers 1-27 or sub-chapter IDs: {list(SUB_CHAPTERS.keys())}"
    )


def get_output_dir(
    chapter: int | str,
    strategy_id: str,
    *,
    create: bool = True,
) -> Path:
    # 中文说明
    # 获取用于跨章节传递数据的输出目录。
    #
    # 对于需要跨章节传递的案例研究数据，主要使用此函数：
    # - 第 7 章创建 features.parquet -> 第 9 章读取该文件以评估信号
    # - 第 9 章创建 signals.parquet -> 第 12 章读取该文件用于机器学习流水线
    # - 第 12 章创建 predictions.parquet -> 第 18 章读取该文件用于回测
    #
    # 如果已设置 ML4T_OUTPUT_DIR（例如由 pytest 设置），输出会重定向到
    # 临时目录，以免测试覆盖生产数据。
    #
    # 参数：
    #     chapter: 章节编号（1-27）或子章节 ID
    #     strategy_id: 策略标识符（例如 "etfs"、"crypto_perps_funding"）
    #     create: 为 True 时，如果目录不存在，则创建目录
    #
    # 返回值：
    #     输出目录的路径：{chapter_dir}/output/{strategy_id}/
    #
    # 示例：
    #     >>> get_output_dir(7, "etfs")
    #     PosixPath('.../07_defining_the_learning_task/output/etfs')
    #
    #     >>> # 读取上一章的输出
    #     >>> features = pl.read_parquet(get_output_dir(7, "etfs") / "features.parquet")
    #
    #     >>> # 在测试模式下，设有 ML4T_OUTPUT_DIR=/tmp/test
    #     >>> get_output_dir(7, "etfs")
    #     PosixPath('/tmp/test/ch07_etfs')
    """Get output directory for cross-chapter data flow.

    This is the primary function for case study data that flows between chapters:
    - Ch7 creates features.parquet -> Ch9 reads for signal evaluation
    - Ch9 creates signals.parquet -> Ch12 reads for ML pipeline
    - Ch12 creates predictions.parquet -> Ch18 reads for backtest

    When ML4T_OUTPUT_DIR is set (e.g., by pytest), outputs are redirected to
    a temporary directory to prevent tests from overwriting production data.

    Args:
        chapter: Chapter number (1-27) or sub-chapter ID
        strategy_id: Strategy identifier (e.g., "etfs", "crypto_perps_funding")
        create: If True, create directory if it doesn't exist

    Returns:
        Path to output directory: {chapter_dir}/output/{strategy_id}/

    Examples:
        >>> get_output_dir(7, "etfs")
        PosixPath('.../07_defining_the_learning_task/output/etfs')

        >>> # Read from previous chapter
        >>> features = pl.read_parquet(get_output_dir(7, "etfs") / "features.parquet")

        >>> # In test mode with ML4T_OUTPUT_DIR=/tmp/test
        >>> get_output_dir(7, "etfs")
        PosixPath('/tmp/test/ch07_etfs')
    """
    import os

    # 测试模式：允许单独重定向章节输出，不受案例研究输出设置的影响。
    test_output = os.environ.get("ML4T_CHAPTER_OUTPUT_DIR") or os.environ.get("ML4T_OUTPUT_DIR")
    if test_output:
        # 获取章节编号，用于给目录命名
        if isinstance(chapter, int):
            ch_num = chapter
        else:
            # 子章节：原样使用字符串
            ch_num = chapter
        output_dir = (
            Path(test_output) / f"ch{ch_num:02d}_{strategy_id}"
            if isinstance(ch_num, int)
            else Path(test_output) / f"{ch_num}_{strategy_id}"
        )
        if create:
            output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    # 生产模式：使用常规章节输出目录
    chapter_dir = get_chapter_dir(chapter)
    output_dir = chapter_dir / "output" / strategy_id

    if create:
        output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def require_chapter_inputs(inputs: dict[Path, str]) -> None:
    # 中文说明
    # 如果缺少由前面的笔记本生成的输入，则停止执行。
    #
    # Git 会忽略章节输出（`.gitignore` 中的 `*/output/`），因此新克隆的仓库或
    # 新建的工作树中都没有这些输出。如果笔记本用默认值替代缺失的输入，就会
    # 正常运行到结束，不报告错误，并写出一个没有图的页面。该页仍会加上来源标记，
    # 也能通过提交钩子检查，因此空白页面也可以提交。
    # 在此处抛出异常才能让执行及时停止。
    #
    # 参数：
    #     inputs: 将每个必需的输入路径映射到生成该输入的笔记本文件名（不含扩展名）。
    #
    # 异常：
    #     FileNotFoundError: 列出每个缺失的路径及生成相应输入所需运行的笔记本。
    """Refuse to continue when an input an earlier notebook produces is absent.

    Chapter outputs are gitignored (`.gitignore`: `*/output/`), so a fresh clone or a
    fresh worktree has none of them. A notebook that substitutes defaults instead runs
    to completion, reports no error, and writes a page with no figures on it - the
    provenance stamp applies and the commit hooks pass, so the empty page is
    committable. Raising here is what turns that into a stop.

    Args:
        inputs: Each required path mapped to the notebook stem that produces it.

    Raises:
        FileNotFoundError: Naming every missing path and the notebook to run for it.
    """
    missing = [(path, producer) for path, producer in inputs.items() if not path.exists()]
    if not missing:
        return

    # 显示文字：缺少应由本章前面的笔记本生成的以下输入：
    print("\n  Missing inputs produced by earlier notebooks in this chapter:\n")
    for path, producer in missing:
        # 显示文字：`{display_path(path)}`  （先运行 `{producer}`）
        print(f"    {display_path(path)}  (run {producer} first)")
    # 显示文字：这些是 Git 会忽略的章节输出，因此新克隆的仓库或
    print("\n  These are chapter outputs, which are gitignored, so a fresh clone or")
    # 显示文字：新建的工作树中都没有这些输出，只有运行相应的笔记本后才会生成。
    print("  worktree has none of them until the producing notebooks have run.\n")

    raise FileNotFoundError(
        "Missing chapter inputs: "
        + ", ".join(f"{display_path(path)} (from {producer})" for path, producer in missing)
    )


def get_case_study_source_dir(strategy_id: str) -> Path:
    # 中文说明
    # 获取纳入版本控制的案例研究目录，优先使用与仓库同级的 dev 目录中的资源。
    """Get the source-controlled case study directory, preferring sibling dev assets."""
    dev_case_dir = REPO_ROOT.parent / "dev" / "case_studies" / strategy_id
    if dev_case_dir.exists():
        return dev_case_dir
    return REPO_ROOT / "case_studies" / strategy_id


def get_case_study_dir(strategy_id: str, *, create: bool = True) -> Path:
    # 中文说明
    # 获取指定策略的案例研究目录。
    #
    # 案例研究集中存放在 CASE_STUDIES_DIR 下（默认路径为 repo_root/case_studies/）。
    # 每个策略都有自己的目录，其中按阶段划分子目录：
    #
    #     case_studies/{strategy_id}/
    #     ├── exploration/           # 第 6 章 先验假设与探索性数据分析
    #     ├── labels/                # 第 7 章 标签与评估
    #     ├── features/              # 第 8-10 章 特征工程
    #     ├── models/                # 第 11-15 章 机器学习模型
    #     │   ├── linear/            # 第 11 章
    #     │   ├── gbm/               # 第 12 章
    #     │   ├── deep_learning/     # 第 13 章
    #     │   ├── latent_factors/    # 第 14 章
    #     │   └── causal/            # 第 15 章
    #     ├── backtest/              # 第 16-19 章 策略实施
    #     │   ├── simulation/        # 第 16 章
    #     │   ├── portfolio/         # 第 17 章
    #     │   ├── costs/             # 第 18 章
    #     │   └── risk/              # 第 19 章
    #     └── synthesis/             # 第 20 章 策略开发成果整合
    #
    # 如果已设置 ML4T_OUTPUT_DIR（例如由 pytest 设置），输出会重定向到
    # 临时目录，以免测试覆盖生产数据。
    #
    # 参数：
    #     strategy_id: 策略标识符（例如 "etfs"、"crypto_perps_funding"）
    #     create: 为 True 时，如果目录不存在，则创建目录
    #
    # 返回值：
    #     案例研究目录的路径：case_studies/{strategy_id}/
    #
    # 示例：
    #     >>> get_case_study_dir("etfs")
    #     PosixPath('.../case_studies/etfs')
    #
    #     >>> # 使用阶段子目录的典型用法
    #     >>> CASE_DIR = get_case_study_dir("etfs")
    #     >>> features.write_parquet(CASE_DIR / "features" / "features.parquet")
    #
    #     >>> # 在测试模式下，设有 ML4T_OUTPUT_DIR=/tmp/test
    #     >>> get_case_study_dir("etfs")
    #     PosixPath('/tmp/test/etfs')
    """Get the case study directory for a strategy.

    Case studies are centralized under CASE_STUDIES_DIR (default: repo_root/case_studies/).
    Each strategy has its own directory with stage-based subdirectories:

        case_studies/{strategy_id}/
        ├── exploration/           # Ch6 priors & EDA
        ├── labels/                # Ch7 labels & evaluation
        ├── features/              # Ch8-10 feature engineering
        ├── models/                # Ch11-15 ML models
        │   ├── linear/            # Ch11
        │   ├── gbm/               # Ch12
        │   ├── deep_learning/     # Ch13
        │   ├── latent_factors/    # Ch14
        │   └── causal/            # Ch15
        ├── backtest/              # Ch16-19 strategy implementation
        │   ├── simulation/        # Ch16
        │   ├── portfolio/         # Ch17
        │   ├── costs/             # Ch18
        │   └── risk/              # Ch19
        └── synthesis/             # Ch20 strategy development synthesis

    When ML4T_OUTPUT_DIR is set (e.g., by pytest), outputs are redirected to
    a temporary directory to prevent tests from overwriting production data.

    Args:
        strategy_id: Strategy identifier (e.g., "etfs", "crypto_perps_funding")
        create: If True, create directory if it doesn't exist

    Returns:
        Path to case study directory: case_studies/{strategy_id}/

    Examples:
        >>> get_case_study_dir("etfs")
        PosixPath('.../case_studies/etfs')

        >>> # Typical usage with stage subdirectory
        >>> CASE_DIR = get_case_study_dir("etfs")
        >>> features.write_parquet(CASE_DIR / "features" / "features.parquet")

        >>> # In test mode with ML4T_OUTPUT_DIR=/tmp/test
        >>> get_case_study_dir("etfs")
        PosixPath('/tmp/test/etfs')
    """
    import os

    # 测试模式：将输出重定向到临时目录（防止覆盖生产数据）
    test_output = os.environ.get("ML4T_OUTPUT_DIR")
    if test_output:
        output_dir = Path(test_output) / strategy_id
    else:
        from utils import CASE_STUDIES_DIR

        output_dir = CASE_STUDIES_DIR / strategy_id

    if create:
        output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


# =============================================================================
# 访问注册表
# =============================================================================


def registry_readonly_uri(registry: Path | str) -> str:
    # 中文说明
    # 为案例研究注册表构造只读 SQLite URI。
    #
    # ``mode=ro`` 将连接设为只读。``immutable=1`` 则向 SQLite 作出另一项保证：
    # 文件在打开期间不会发生变化。基于这项保证，SQLite 会跳过加锁，
    # 也不会打开 ``-wal`` 辅助文件，因此读到的只是主文件在最近几次提交之前
    # 保存的内容。
    #
    # 只有一种注册表满足这项保证，即由 ``scripts/download_artifacts.py``
    # 安装的注册表。该脚本先对照清单校验文件包，然后将整个
    # ``run_log`` 目录树设为不可写。此时还必须设置该标志，因为这些注册表采用
    # WAL 模式，除非明确告知文件不会变化，否则 WAL 读取器必须创建 ``-shm`` 辅助文件。
    # 如果未设置该标志，第一次查询就会报错 ``attempt to write a readonly database``。
    # 因此，是否设置该标志取决于是否仍有程序能写入该目录。
    # 只有目录不可写时，上述保证才成立。
    """Build a read-only SQLite URI for a case-study registry.

    ``mode=ro`` is what makes the connection read-only. ``immutable=1`` promises SQLite
    something else - that the file cannot change while it is open - and on that promise it
    skips locking and never opens the ``-wal`` sidecar, so it reads whatever the main file
    held before the most recent commits.

    The promise is true of exactly one registry: one that ``scripts/download_artifacts.py``
    installed, which verifies the bundle against its manifest and then leaves the whole
    ``run_log`` tree unwritable. There the flag is also required, because the registries are
    WAL-mode and a WAL reader has to create the ``-shm`` sidecar unless it is told the file
    cannot change; without it the first query raises ``attempt to write a readonly database``.
    So the flag is decided by whether anything can still write to the directory, which is the
    same condition that makes the promise true.
    """
    path = Path(registry).resolve()
    # `as_uri()` 对路径进行百分号编码。如果直接插入原始路径，检出目录路径中的
    # `?` 或 `#` 就会被当作 URI 语法，从而可能打开其他文件，或根本打不开文件。
    uri = f"{path.as_uri()}?mode=ro"
    if not os.access(path.parent, os.W_OK):
        uri += "&immutable=1"
    return uri


# =============================================================================
# 数据集 ID（第 2 层命名）
# =============================================================================

DATASET_IDS = frozenset(
    {
        "etf",
        "crypto",
        "futures",
        "fx",
        "equities_us",
        "equities_nasdaq100",
        "equities_sp500",
        "options_sp500",
    }
)


# =============================================================================
# 章节路径常量（可直接导入）
# =============================================================================

CH01 = REPO_ROOT / CHAPTERS[1]
CH02 = REPO_ROOT / CHAPTERS[2]
CH03 = REPO_ROOT / CHAPTERS[3]
CH04 = REPO_ROOT / CHAPTERS[4]
CH05 = REPO_ROOT / CHAPTERS[5]
CH06 = REPO_ROOT / CHAPTERS[6]
CH07 = REPO_ROOT / CHAPTERS[7]
CH08 = REPO_ROOT / CHAPTERS[8]
CH09 = REPO_ROOT / CHAPTERS[9]
CH10 = REPO_ROOT / CHAPTERS[10]
CH11 = REPO_ROOT / CHAPTERS[11]
CH12 = REPO_ROOT / CHAPTERS[12]
CH13 = REPO_ROOT / CHAPTERS[13]
CH14 = REPO_ROOT / CHAPTERS[14]
CH15 = REPO_ROOT / CHAPTERS[15]
CH16 = REPO_ROOT / CHAPTERS[16]
CH17 = REPO_ROOT / CHAPTERS[17]
CH18 = REPO_ROOT / CHAPTERS[18]
CH19 = REPO_ROOT / CHAPTERS[19]
CH20 = REPO_ROOT / CHAPTERS[20]
CH21 = REPO_ROOT / CHAPTERS[21]
CH22 = REPO_ROOT / CHAPTERS[22]
CH23 = REPO_ROOT / CHAPTERS[23]
CH24 = REPO_ROOT / CHAPTERS[24]
CH25 = REPO_ROOT / CHAPTERS[25]
CH26 = REPO_ROOT / CHAPTERS[26]
CH27 = REPO_ROOT / CHAPTERS[27]

__all__ = [
    # 注册表
    "CHAPTERS",
    "SUB_CHAPTERS",
    "STRATEGY_IDS",
    "CHAPTER_STAGES",
    "CASE_STUDIES",  # 旧版别名
    "DATASET_IDS",
    "REPO_ROOT",
    # 函数
    "get_chapter_dir",
    "get_output_dir",
    "get_case_study_dir",
    "registry_readonly_uri",
    # 常量
    "CH01",
    "CH02",
    "CH03",
    "CH04",
    "CH05",
    "CH06",
    "CH07",
    "CH08",
    "CH09",
    "CH10",
    "CH11",
    "CH12",
    "CH13",
    "CH14",
    "CH15",
    "CH16",
    "CH17",
    "CH18",
    "CH19",
    "CH20",
    "CH21",
    "CH22",
    "CH23",
    "CH24",
    "CH25",
    "CH26",
    "CH27",
]
