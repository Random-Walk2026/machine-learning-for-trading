# 中文说明
# ML4T 数据下载脚本共用的工具。
#
# 提供以下功能：
# - 统一解析命令行参数，支持 --dry-run、--data-path、--force、--verbose
# - 通过 utils.config 统一解析路径
# - 为数据集下载脚本提供 YAML 配置辅助函数
# - 检查模块能否导入，并在出错时给出处理提示
# - 统一输出格式
# - 原子写入文件
# - 输出下载摘要
# - 确认 DataBento 费用提示
"""Shared utilities for ML4T data download scripts.

Provides:
- Standardized argument parsing with --dry-run, --data-path, --force, --verbose
- Standardized path resolution via utils.config
- YAML config helpers for dataset download scripts
- Import checking with helpful errors
- Consistent output formatting
- Atomic file writes
- Download summary reporting
- DataBento cost acknowledgment
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path
from typing import Any

_repo_root = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------


def resolve_data_dir(cli_arg: Path | None = None) -> Path:
    # 中文说明
    # 按统一的优先级确定数据目录。
    #
    # 优先级：
    # 1. 命令行参数（最高）
    # 2. ML4T_DATA_PATH 环境变量（来自 utils.config）
    # 3. <repo>/data（默认）
    """Resolve data directory with standardized precedence.

    Priority:
    1. CLI argument (highest)
    2. ML4T_DATA_PATH environment variable (from utils.config)
    3. <repo>/data (default)
    """
    if cli_arg is not None:
        path = Path(cli_arg).expanduser().resolve()
        # 显示文字：使用的数据路径（命令行参数）：`{path}`
        print(f"Using data path (CLI): {path}")
        return path

    try:
        from utils.config import ML4T_DATA_PATH

        # 显示文字：使用的数据路径（ML4T_DATA_PATH）：`{ML4T_DATA_PATH}`
        print(f"Using data path (ML4T_DATA_PATH): {ML4T_DATA_PATH}")
        return ML4T_DATA_PATH
    except (ImportError, FileNotFoundError):
        pass

    env_dir = os.environ.get("ML4T_DATA_PATH")
    if env_dir:
        path = Path(env_dir).expanduser().resolve()
        # 显示文字：使用的数据路径（环境变量）：`{path}`
        print(f"Using data path (env): {path}")
        return path

    default_path = _repo_root / "data"
    # 显示文字：使用的数据路径（默认）：`{default_path}`
    print(f"Using data path (default): {default_path}")
    default_path.mkdir(parents=True, exist_ok=True)
    return default_path


# ---------------------------------------------------------------------------
# 环境
# ---------------------------------------------------------------------------


def load_dotenv(env_file: Path | None = None):
    # 中文说明
    # 从 .env 文件加载环境变量。
    """Load environment variables from .env file."""
    if env_file is None:
        env_file = _repo_root / ".env"

    if not env_file.exists():
        return

    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if value and not os.getenv(key):
                os.environ[key] = value


def require_env(var: str, hint: str | None = None) -> str:
    # 中文说明
    # 获取必需的环境变量，若未设置则给出提示并退出。
    """Get required environment variable or exit with helpful message."""
    value = os.getenv(var)
    if not value:
        # 显示文字：错误：未设置 `{var}`
        print(f"ERROR: {var} not set")
        if hint:
            print(f"       {hint}")
        # 显示文字：请在 .env 文件中添加：`{var}`=your-value
        print(f"       Add to .env file: {var}=your-value")
        sys.exit(1)
    assert value is not None
    return value


def check_import(module: str, install_hint: str):
    # 中文说明
    # 检查模块能否导入，若无法导入则给出提示并退出。
    """Check if module can be imported, exit with helpful message if not."""
    try:
        __import__(module)
    except ImportError as e:
        # 显示文字：错误：`{module}` 不可用
        print(f"ERROR: {module} not available")
        print(f"       Run: {install_hint}")
        print(f"       ({e})")
        sys.exit(1)


# ---------------------------------------------------------------------------
# YAML 配置辅助函数（来自 book_config）
# ---------------------------------------------------------------------------


def load_section(config_path: str | Path, section: str) -> dict[str, Any]:
    # 中文说明
    # 从配置文件中加载一个 YAML 顶层配置节。
    """Load a top-level YAML section from a config file."""
    import yaml

    path = Path(config_path).expanduser()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return raw.get(section, {})


def resolve_storage_path(data_root: Path, configured_path: str | None, fallback: str) -> Path:
    # 中文说明
    # 以选定的 ML4T 数据根目录为基准解析存储路径。
    """Resolve storage path relative to the selected ML4T data root."""
    raw_path = configured_path or fallback
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else data_root / path


def flatten_group_values(groups: dict[str, Any], values_key: str) -> list[str]:
    # 中文说明
    # 将交易标的代码或交易对等分组配置值合并成一个列表，去除重复项并保留原有顺序。
    """Flatten grouped config values like symbols or pairs into a unique ordered list."""
    values: list[str] = []
    seen: set[str] = set()

    for group in groups.values():
        if not isinstance(group, dict):
            continue
        for value in group.get(values_key, []):
            if value not in seen:
                values.append(value)
                seen.add(value)

    return values


def save_dataset_profile(
    df,
    data_path: str | Path,
    *,
    source: str,
    timestamp_col: str = "timestamp",
    symbol_col: str | None = "symbol",
) -> Path:
    # 中文说明
    # 生成数据集概况，并保存到数据文件所在的目录。
    """Generate and save a dataset profile next to a data file."""
    from ml4t.data.storage.data_profile import generate_profile, get_profile_path, save_profile

    path = Path(data_path)
    profile = generate_profile(
        df, source=source, timestamp_col=timestamp_col, symbol_col=symbol_col
    )
    profile_path = get_profile_path(path)
    save_profile(profile, profile_path)
    return profile_path


# ---------------------------------------------------------------------------
# DataBento
# ---------------------------------------------------------------------------


def patch_databento_symbology():
    # 中文说明
    # 修复 databento 0.72.0 中 insert_metadata 要求存在 'asset' 键的问题。
    """Patch databento 0.72.0 bug where insert_metadata expects 'asset' key."""
    try:
        import databento.common.symbology as sym
    except ImportError:
        return

    if getattr(sym.InstrumentMap.insert_metadata, "_ml4t_patched", False):
        return

    _orig = sym.InstrumentMap.insert_metadata

    def _patched(self, metadata):
        mappings = metadata.mappings
        if mappings:
            for _symbol_in, entries in mappings.items():
                for entry in entries:
                    if "asset" not in entry and "symbol" in entry:
                        entry["asset"] = entry["symbol"]

        class _PatchedMeta:
            # 中文说明
            # 返回修正后映射的轻量包装类。
            """Thin wrapper that returns fixed mappings."""

            def __init__(self, orig, fixed_mappings):
                self._orig = orig
                self._fixed = fixed_mappings

            @property
            def mappings(self):
                return self._fixed

            def __getattr__(self, name):
                return getattr(self._orig, name)

        return _orig(self, _PatchedMeta(metadata, mappings))

    _patched._ml4t_patched = True
    sym.InstrumentMap.insert_metadata = _patched


DATABENTO_WARNING = """
================================================================================
                    DATABENTO API - PAID SERVICE WARNING
================================================================================

This download uses the DataBento API which is a PAID service.

IMPORTANT INFORMATION:
  - DataBento requires registration with a credit card on file
  - As of February 2026, DataBento offers a $125 sign-up credit for new accounts
  - This credit is sufficient to cover the ML4T book datasets:
    * CME Futures (continuous contracts): ~$75
    * MBO Tick Data (3 symbols, 10 days): ~$10-15

WARNINGS:
  - If you have already used your sign-up credit on other downloads,
    this download WILL BE CHARGED to your credit card
  - DataBento may change or remove the sign-up credit at any time
  - Cost estimates are approximate; actual costs may vary
  - YOU are responsible for managing your DataBento account and costs

ESTIMATED COST FOR THIS DOWNLOAD: ${estimated_cost:.2f}

================================================================================
"""


def databento_acknowledge(estimated_cost: float, force: bool = False) -> bool:
    # 中文说明
    # 显示 DataBento 费用警告，并要求用户明确确认。
    """Display DataBento cost warning and require explicit acknowledgment."""
    print(DATABENTO_WARNING.format(estimated_cost=estimated_cost))

    if force:
        # 显示文字：已设置 --force 选项，将跳过交互式确认并继续。
        print("--force flag set: Proceeding without interactive confirmation.")
        # 显示文字：使用 --force 即表示您已知悉上述警告。
        print("By using --force, you acknowledge the above warnings.")
        return True

    # 显示文字：要继续本次下载，请原样输入：I UNDERSTAND
    print("To proceed with this download, type exactly: I UNDERSTAND")
    # 显示文字：要取消，请按 Ctrl+C 或输入其他任意内容。
    print("To cancel, press Ctrl+C or type anything else.")
    print()

    try:
        # 显示文字：您的答复：
        response = input("Your response: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nDownload cancelled.")
        return False

    if response == "I UNDERSTAND":
        # 显示文字：已收到确认。正在继续下载...
        print("\nAcknowledgment received. Proceeding with download...")
        return True
    else:
        # 显示文字：您输入的 '`{response}`' 与 'I UNDERSTAND' 不匹配。
        print(f"\nResponse '{response}' does not match 'I UNDERSTAND'.")
        # 显示文字：为保护您的权益，已取消下载。
        print("Download cancelled for your protection.")
        return False


def databento_estimate_only_notice(estimated_cost: float) -> None:
    # 中文说明
    # 输出预估费用，不询问是否下载。
    """Print cost estimate without prompting for download."""
    print("\n" + "=" * 70)
    # 显示文字：DataBento 费用估算（不下载 - 仅估算）
    print("DATABENTO COST ESTIMATE (No download - estimate only)")
    print("=" * 70)
    # 显示文字：预估费用：$`{estimated_cost:.2f}`
    print(f"\n  Estimated cost: ${estimated_cost:.2f}")
    print()
    # 显示文字：注意：截至 2026 年 2 月，DataBento 新账户可获得 $125 的抵扣额度。
    print("  Note: As of Feb 2026, new DataBento accounts receive $125 credit.")
    # 显示文字：如果您的抵扣额度已用完，将按此金额收费。
    print("        If your credit is exhausted, this amount will be charged.")
    print()
    # 显示文字：要继续下载，请在运行时去掉 --estimate-only 选项。
    print("  To proceed with download, run without --estimate-only flag.")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# 输出格式
# ---------------------------------------------------------------------------


def print_section(title: str, char: str = "=", width: int = 60):
    # 中文说明
    # 按指定格式输出小节标题。
    """Print a formatted section header."""
    print("\n" + char * width)
    print(title)
    print(char * width)


def atomic_write_parquet(df, path: Path):
    # 中文说明
    # 将 Polars DataFrame 写入 Parquet 文件，并通过原子重命名完成写入。
    """Write Polars DataFrame to parquet with atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_file = path.parent / f".{path.name}.tmp"

    try:
        df.write_parquet(tmp_file)
        tmp_file.replace(path)
    except Exception as e:
        if tmp_file.exists():
            tmp_file.unlink()
        raise e


def get_repo_root() -> Path:
    # 中文说明
    # 获取仓库根目录。
    """Get repository root directory."""
    return _repo_root


def create_base_parser(description: str) -> argparse.ArgumentParser:
    # 中文说明
    # 创建支持 ML4T 标准下载选项的参数解析器。
    """Create argument parser with standard ML4T download flags."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data exists",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output",
    )
    return parser


def print_download_summary(stats: dict, dry_run: bool = False) -> None:
    # 中文说明
    # 按统一格式输出下载摘要。
    """Print standardized download summary."""
    prefix = "[DRY RUN] " if dry_run else ""
    print_section(f"{prefix}SUMMARY")
    for key, value in stats.items():
        display_key = key.replace("_", " ").title()
        if isinstance(value, int) and value > 1000:
            print(f"  {display_key}: {value:,}")
        elif isinstance(value, float):
            print(f"  {display_key}: {value:.2f}")
        else:
            print(f"  {display_key}: {value}")


def print_dry_run_notice() -> None:
    # 中文说明
    # 输出提示，说明本次为试运行。
    """Print notice that this is a dry run."""
    print("\n" + "=" * 60)
    # 显示文字：试运行 - 不会下载任何数据
    print("DRY RUN - No data will be downloaded")
    # 显示文字：去掉 --dry-run 即可实际下载
    print("Remove --dry-run to actually download")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# 每日增量更新
# ---------------------------------------------------------------------------


def last_complete_daily_bar(
    now: dt.datetime | None = None,
    exchange_tz: str = "America/New_York",
) -> dt.date:
    # 中文说明
    # 向供应商请求日线数据时应使用的最晚日期。
    #
    # 交易时段尚未结束，当日记录就不能算作一根完整的日 K 线。Yahoo 会为交易所当前日期发布一行数据，
    # 其中成交量仍在累积，开盘价、最高价、最低价和收盘价均为空值。
    # ml4t-data 的数据提供器会拒绝价格为空值的 K 线，
    # 报错如下::
    #
    #     DataValidationError: yahoo: Column 'open' contains 1 null values
    #
    # 因此，值得请求的最晚日期是交易所当前日期的前一天。
    # 日期要按交易所当地时间确定：纽约时间 22:00 时，UTC 日期已是次日，
    # 因此按 UTC 推算的截止日期仍会包含刚刚收盘的交易时段。
    # 如果截止日期恰逢周末或节假日，供应商会返回此前最后一个交易时段的数据，
    # 实际截止点相同。
    #
    # 这个日期只是尝试的起点，不能保证当日数据完整，因此
    # :func:`update_through_last_complete_bar` 会按需从该日期向前回退，
    # 而不直接采信它。占位行通常会在收盘后几小时内补全。公开仓库的 `ch02-03` 作业
    # 在 23:55Z 至 02:21Z 之间启动时均告失败，从 2026-09-02 的 02:53Z 起启动时则成功。
    # 但占位行有时迟迟未补全：Yahoo 的 AAPL 2026-09-03 日 K 线
    # 到次日 04:20Z，也就是收盘后八个半小时，仍为 `NaN, NaN, NaN, NaN, 37197362`。
    # 任何日历规则
    # 都无法区分这两种情况。
    """The newest date a daily fetch should ask a vendor for.

    A daily bar for the session in progress is not a bar. Yahoo publishes the
    current exchange date as a row with accumulating volume and null
    open/high/low/close, and ml4t-data's provider rejects a bar whose prices are
    null::

        DataValidationError: yahoo: Column 'open' contains 1 null values

    So the newest date worth asking for is the one before the current exchange
    date. Exchange time, not UTC: at 22:00 in New York the UTC date is already
    tomorrow, so a UTC-derived bound still asks for the session that just closed.
    When that date is a weekend or a holiday the vendor returns the last session
    before it, which is the same bound.

    This is a starting point and not a guarantee, which is why
    :func:`update_through_last_complete_bar` retreats from it rather than trusting
    it. The placeholder row usually resolves a few hours after the close - the
    public repository's `ch02-03` job was red on runs started between 23:55Z and
    02:21Z and green from 02:53Z on 2026-09-02 - but it does not always: Yahoo's
    2026-09-03 daily bar for AAPL was still `NaN, NaN, NaN, NaN, 37197362` at
    04:20Z the next day, eight and a half hours after the close. No calendar rule
    can tell those two apart.
    """
    from zoneinfo import ZoneInfo

    now = now or dt.datetime.now(dt.UTC)
    return now.astimezone(ZoneInfo(exchange_tz)).date() - dt.timedelta(days=1)


def _rejected_as_incomplete(error: BaseException) -> bool:
    # 中文说明
    # 判断请求是否已到达数据提供器，却因所请求的时间窗口被拒而失败。
    #
    # `FetchManager.fetch_raw` 会将数据提供器的错误作为普通的 `Exception` 重新抛出，
    # 并附上原始异常，因此可以从 `__cause__` 中的异常类型判断*出错原因*。
    # 遇到网络错误或交易标的代码错误时，没有理由缩短请求窗口。
    """Whether the provider refused the window rather than failing to reach it.

    `FetchManager.fetch_raw` re-raises a provider error as a bare `Exception`
    with the original attached, so the class that says *why* is on `__cause__`.
    A network or symbol error is not a reason to ask for a shorter window.
    """
    try:
        from ml4t.data.core.exceptions import DataValidationError
    except ImportError:  # pragma: no cover - ml4t-data is a hard dependency here
        return False
    return isinstance(error.__cause__ or error, DataValidationError)


# 最多回退多少天才放弃并重新抛出异常。五天足以覆盖一个长周末
# 再加一个节假日。如果供应商的数据滞后更久，调用方就不应
# 掩盖这一问题。
MAX_RETREAT_DAYS = 5


def update_through_last_complete_bar(
    manager: Any,
    storage: Any,
    symbol: str,
    *,
    provider: str,
    lookback_days: int = 7,
    asset_class: str = "equities",
    frequency: str = "daily",
    through: dt.date | None = None,
    max_retreat_days: int = MAX_RETREAT_DAYS,
) -> int:
    # 中文说明
    # 将上次存储的最后一根 K 线之后的每根 K 线合并到现有数据中，并返回合并后的行数。
    #
    # 这与 ``DataManager.update()`` 执行的是同一种增量更新，唯一区别
    # 决定了更新能否成功：``update()`` 获取数据时将截止时间设为
    # ``datetime.now(UTC)``，因此总会请求当前尚未结束的交易时段，
    # 而数据提供器会拒绝这样的请求。
    #
    # 窗口的截止日期需要通过尝试来确定，无法直接算出。首先使用
    # :func:`last_complete_daily_bar` 给出的日期，只要数据提供器因数据不完整而拒绝
    # 该窗口，就将截止日期向前移一天，直到取到供应商实际发布的最新
    # K 线。日历规则做不到这一点：占位行通常会在收盘几小时后补全，
    # 有时却始终没有补全。单看日期，
    # 这两种情况毫无区别。
    #
    # 如果错误并非源于数据提供器拒绝数据，例如网络故障或交易标的代码未知，
    # 就立即抛出异常。如果所有候选窗口均被拒绝，也会抛出异常。
    # 回退时绝不会采用无法延长已存储面板数据时间范围的窗口，
    # 否则，供应商在窗口*内部*提供的一行错误数据就会被跳过，
    # 错误也就不会上报。
    #
    # 重新获取与已存数据重叠的 ``lookback_days`` 天数据，再按 ``timestamp`` 去重。
    # 这样，如果供应商在某根 K 线首次入库后修订了它，修订后的记录就会替换
    # 原记录，避免重复。
    """Merge every bar since the last stored one into storage; return the row count.

    This is the delta ``DataManager.update()`` performs, with the one difference
    that decides whether it runs at all: ``update()`` fetches to
    ``datetime.now(UTC)`` and so always asks for the session in progress, which
    the provider rejects.

    The end of the window is found rather than computed. It starts at
    :func:`last_complete_daily_bar` and steps back a day at a time while the
    provider refuses the window as incomplete, so the fetch lands on the newest
    bar the vendor has actually published. A calendar rule cannot do this: the
    placeholder row usually resolves a few hours after the close and sometimes
    does not resolve at all, and both look identical from a date.

    An error that is not the provider refusing the data - a network failure, an
    unknown symbol - is raised immediately, and so is a refusal that survives
    every candidate. The walk never retreats to a window that cannot extend the
    stored panel, because a row the vendor has wrong *inside* the window would
    otherwise be stepped over rather than reported.

    ``lookback_days`` of overlap is refetched and deduplicated on ``timestamp``,
    so a bar the vendor revised after it was first stored is replaced rather than
    duplicated.
    """
    import polars as pl

    key = f"{asset_class}/{frequency}/{symbol}"
    stored = storage.read(key).collect()
    if stored.is_empty():
        raise ValueError(f"No stored data for {key}; load it before updating")

    latest_stored = stored["timestamp"].max()
    last_stored = latest_stored.date()
    start = last_stored - dt.timedelta(days=lookback_days)
    newest = through or last_complete_daily_bar()

    if newest <= last_stored:
        return stored.height

    fresh = None
    refusal: BaseException | None = None
    for step in range(max_retreat_days + 1):
        end = newest - dt.timedelta(days=step)
        # 一旦窗口无法再增加 K 线，就停止回退。否则，若无效行出现在窗口
        # *内部*，而非回退原本要处理的末行，截止日期就可能退到该行之前，将其跳过。
        # 缩短后的窗口会通过验证，合并的数据却全是面板中已有的记录，
        # 写入的元数据还会显示
        # 面板数据已是最新。无法延长已存数据时间范围的窗口不能解决原请求
        # 被拒的问题，因此仍应抛出原来的异常。
        if end <= last_stored:
            break
        try:
            fresh = manager.fetch(symbol, start.isoformat(), end.isoformat(), provider=provider)
            break
        except Exception as error:
            if not _rejected_as_incomplete(error):
                raise
            refusal = refusal or error

    if fresh is None:
        if refusal is not None:
            raise refusal
        return stored.height

    # 仅凭截止日期，无法断定缩短后的窗口中有新的 K 线。如果已存数据截至
    # 周五，而周一有一行错误数据，回退后的候选截止日期就是周日。虽然周日
    # 晚于最后一个已存日期，返回的数据却仍然只到周五，
    # 这样就会跳过错误行并报告成功。要确定有无新增 K 线，
    # 只能检查窗口实际返回的数据。仅对回退后得到的窗口才要求有新增 K 线：
    # 如果此前没有请求被拒，即使返回的数据中没有新时间戳，
    # 也可能包含对已有时间戳所对应记录的修订。
    extends = not fresh.is_empty() and fresh["timestamp"].max() > latest_stored
    if refusal is not None and not extends:
        raise refusal

    merged = (
        pl.concat([stored, fresh.select(stored.columns)], how="vertical")
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )
    if merged.equals(stored.sort("timestamp")):
        return stored.height
    first, last = merged["timestamp"].min(), merged["timestamp"].max()
    updated_at = dt.datetime.now(dt.UTC)
    # 此处的元数据块与 ml4t-data 自身的 `update_manager._write_updated` 写入的元数据块
    # 逐字段一致。`preserve_metadata=True` 会保留加载时写入的其余字段，因此
    # 这里省略的字段仍描述首次加载时的状态。`18_data_management` 会输出
    # `last_updated`，而 `BulkManager.get_stale_symbols` 会读取嵌套字段
    # `attributes.last_update`，并将缺少该值的交易标的视为数据已过期。传入
    # `last_updated=None` 会清除继承的值，这样读取时得到的就是本次提交
    # 生成的新 UTC 时间戳。
    storage.write(
        merged,
        key,
        metadata={
            "start_date": first,
            "end_date": last,
            "last_updated": None,
            "data_range": {"start": str(first), "end": str(last)},
            "attributes": {"last_update": updated_at.astimezone().replace(tzinfo=None).isoformat()},
        },
        preserve_metadata=True,
    )
    return merged.height
