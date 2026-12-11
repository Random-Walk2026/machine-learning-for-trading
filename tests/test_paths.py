# 中文说明
# utils/paths.py 测试——章节和案例研究的路径解析。
#
# 这些测试锁定 ML4T_OUTPUT_DIR（用于测试隔离的环境变量）的重定向行为，
# 以及章节和策略注册表的输入校验规则。重定向至关重要：
# 每个案例研究的流水线笔记本都依赖它，
# 以免在测试期间覆盖生产产物。
"""Tests for utils/paths.py — chapter/case-study path resolution.

Pins the redirection semantics of ML4T_OUTPUT_DIR (test isolation env var)
and the input validation on the chapter/strategy registries. The redirection
behavior is load-bearing: every case-study pipeline notebook depends on it
to avoid overwriting production artifacts during tests.
"""

from __future__ import annotations

import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest

from utils.paths import (
    CHAPTERS,
    REPO_ROOT,
    STRATEGY_IDS,
    display_path,
    get_case_study_dir,
    get_chapter_dir,
    get_output_dir,
    registry_readonly_uri,
    require_chapter_inputs,
)

# -----------------------------------------------------------------------------
# display_path
# -----------------------------------------------------------------------------


def test_display_path_makes_repository_path_relative() -> None:
    assert display_path(REPO_ROOT / "case_studies" / "etfs") == "case_studies/etfs"


def test_display_path_redacts_configured_output_root(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    path = tmp_path / "etfs" / "run_log" / "latent_factors.log"
    assert display_path(path) == "<ML4T_OUTPUT_DIR>/etfs/run_log/latent_factors.log"


def test_display_path_preserves_unrelated_and_relative_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path / "output"))
    unrelated = tmp_path / "other" / "artifact.txt"

    assert display_path(unrelated) == str(unrelated)
    assert display_path("relative/artifact.txt") == "relative/artifact.txt"


def test_display_path_stays_relative_through_a_symlinked_subdirectory(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # `--case-study` 工作树通过指向产物存储区的符号链接访问 run_log/。
    #
    # 过去，先解析路径再转换为相对路径，会沿着该链接走出仓库，
    # 把存储区的绝对路径写进提交到仓库的笔记本输出中。
    """A `--case-study` worktree reaches run_log/ through a symlink into the artifact store.

    Resolving before relativizing followed that link out of the repository and
    printed the absolute store path into the committed notebook output.
    """
    import utils.paths as paths

    fake_repo = tmp_path / "public-cs"
    (fake_repo / "case_studies" / "etfs").mkdir(parents=True)
    store = tmp_path / "artifacts" / "case_studies" / "etfs" / "run_log"
    store.mkdir(parents=True)
    (store / "registry.db").touch()
    (fake_repo / "case_studies" / "etfs" / "run_log").symlink_to(store)

    monkeypatch.setattr(paths, "REPO_ROOT", fake_repo.resolve())
    monkeypatch.setattr(paths, "_REPO_ROOT_AS_WRITTEN", fake_repo)

    assert (
        paths.display_path(fake_repo / "case_studies" / "etfs" / "run_log" / "registry.db")
        == "case_studies/etfs/run_log/registry.db"
    )


def test_chapters_registry_covers_1_through_27() -> None:
    # 中文说明
    # 本书共有 27 章，注册表必须列出全部章节。
    """The book ships 27 chapters; the registry must enumerate all of them."""
    assert set(CHAPTERS.keys()) == set(range(1, 28))


def test_chapter_directory_names_are_prefixed_by_number() -> None:
    # 中文说明
    # tests/pm_helpers 依靠 NN_ 前缀模式查找笔记本。
    """Notebook discovery in tests/pm_helpers relies on the NN_ prefix pattern."""
    for n, dirname in CHAPTERS.items():
        assert dirname.startswith(f"{n:02d}_"), f"chapter {n} dir {dirname!r} missing prefix"


def test_strategy_ids_match_case_studies_dir() -> None:
    # 中文说明
    # STRATEGY_IDS 应与磁盘上的 case_studies/<id>/ 相对应（结构不变量）。
    """STRATEGY_IDS should mirror case_studies/<id>/ on disk (structure invariant)."""
    cs_root = REPO_ROOT / "case_studies"
    on_disk = {
        p.name
        for p in cs_root.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and p.name not in {"utils", "config"}
    }
    # 校验以 STRATEGY_IDS 注册表为准。on_disk 可以包含额外条目（ignored_subdirs），
    # 但每个已声明的 id 都必须在磁盘上存在。
    missing = STRATEGY_IDS - on_disk
    assert not missing, f"STRATEGY_IDS declare non-existent case studies: {missing}"


# -----------------------------------------------------------------------------
# get_chapter_dir
# -----------------------------------------------------------------------------


def test_get_chapter_dir_returns_absolute_path() -> None:
    path = get_chapter_dir(7)
    assert path.is_absolute()
    assert path.name == "07_defining_the_learning_task"


def test_get_chapter_dir_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="Invalid chapter"):
        get_chapter_dir(99)


def test_get_chapter_dir_rejects_zero() -> None:
    with pytest.raises(ValueError, match="Invalid chapter"):
        get_chapter_dir(0)


# -----------------------------------------------------------------------------
# get_output_dir —— 测试模式下的重定向
# -----------------------------------------------------------------------------


def test_get_output_dir_production_path(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 未设置环境变量 → 写入章节目录下。
    """No env var → writes under the chapter dir."""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("ML4T_CHAPTER_OUTPUT_DIR", raising=False)

    # 使用 create=False，避免在实际仓库中创建目录。
    path = get_output_dir(7, "etfs", create=False)
    assert path == get_chapter_dir(7) / "output" / "etfs"


def test_get_output_dir_redirects_under_ml4t_output_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("ML4T_CHAPTER_OUTPUT_DIR", raising=False)

    path = get_output_dir(7, "etfs")
    assert path == tmp_path / "ch07_etfs"
    assert path.exists()


def test_get_output_dir_chapter_specific_env_wins_over_global(tmp_path, monkeypatch) -> None:
    # 中文说明
    # ML4T_CHAPTER_OUTPUT_DIR 的优先级应高于 ML4T_OUTPUT_DIR。
    """ML4T_CHAPTER_OUTPUT_DIR should take precedence over ML4T_OUTPUT_DIR."""
    ch_dir = tmp_path / "chapter-only"
    global_dir = tmp_path / "global"
    monkeypatch.setenv("ML4T_CHAPTER_OUTPUT_DIR", str(ch_dir))
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(global_dir))

    path = get_output_dir(11, "etfs")
    assert path.parent == ch_dir
    assert not str(path).startswith(str(global_dir))


def test_get_output_dir_zero_pads_chapter_number(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("ML4T_CHAPTER_OUTPUT_DIR", raising=False)

    assert get_output_dir(3, "x").name == "ch03_x"
    assert get_output_dir(11, "x").name == "ch11_x"


# -----------------------------------------------------------------------------
# get_case_study_dir —— 测试模式下的重定向
# -----------------------------------------------------------------------------


def test_get_case_study_dir_production_path(monkeypatch) -> None:
    # 中文说明
    # 未设置环境变量 → 写入 case_studies/{id}/ 下。
    """No env var → writes under case_studies/{id}/."""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)

    path = get_case_study_dir("etfs", create=False)
    assert path == REPO_ROOT / "case_studies" / "etfs"


def test_get_case_study_dir_redirects_under_ml4t_output_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    path = get_case_study_dir("etfs")
    assert path == tmp_path / "etfs"
    assert path.exists()


def test_get_case_study_dir_create_false_does_not_mkdir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    path = get_case_study_dir("etfs", create=False)
    assert not path.exists()


def test_get_case_study_dir_create_true_is_idempotent(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    first = get_case_study_dir("etfs", create=True)
    second = get_case_study_dir("etfs", create=True)
    assert first == second
    assert first.exists()


class TestRequireChapterInputs:
    # 中文说明
    # 缺少章节输入时，笔记本必须停止运行，不能用默认值代替。
    #
    # Git 忽略章节输出，因此新克隆的仓库或新建的工作树都不含这些输出。
    # 以前，06_itch_intraday_patterns 会退回到一些常见的股票代码，继续运行
    # 直至完成，以状态码 0 退出，写出的页面原本应有四幅图，结果一幅也没有。
    # 来源标记仍能加上，提交钩子检查也能通过，因此这个空页面
    # 可以提交到仓库。
    """A notebook whose chapter inputs are absent must stop, not substitute defaults.

    Chapter outputs are gitignored, so a fresh clone or worktree has none of them.
    06_itch_intraday_patterns used to fall back to well-known tickers, run to
    completion, exit 0 and write a page with four figures reduced to none; the
    provenance stamp applied and the commit hooks passed, so the empty page was
    committable.
    """

    def test_present_inputs_pass_silently(self, tmp_path: Path) -> None:
        present = tmp_path / "trades.parquet"
        present.write_bytes(b"")

        require_chapter_inputs({present: "05_itch_trading_activity"})

    def test_a_missing_input_raises_and_names_its_producer(self, tmp_path: Path) -> None:
        missing = tmp_path / "trade_summary.parquet"

        with pytest.raises(FileNotFoundError) as excinfo:
            require_chapter_inputs({missing: "05_itch_trading_activity"})

        message = str(excinfo.value)
        assert "trade_summary.parquet" in message
        assert "05_itch_trading_activity" in message

    def test_every_missing_input_is_reported_not_just_the_first(self, tmp_path: Path) -> None:
        # 中文说明
        # 读者修好一个缺失项并重新运行后，不应还得自行找出下一个缺失项。
        """A reader who fixes one and re-runs should not discover the next one by hand."""
        first = tmp_path / "trade_summary.parquet"
        second = tmp_path / "trades.parquet"
        third = tmp_path / "messages"

        with pytest.raises(FileNotFoundError) as excinfo:
            require_chapter_inputs(
                {
                    first: "05_itch_trading_activity",
                    second: "05_itch_trading_activity",
                    third: "01_itch_parser",
                }
            )

        message = str(excinfo.value)
        assert "trade_summary.parquet" in message
        assert "trades.parquet" in message
        assert "01_itch_parser" in message

    def test_a_present_input_is_not_reported_alongside_a_missing_one(self, tmp_path: Path) -> None:
        present = tmp_path / "trades.parquet"
        present.write_bytes(b"")
        missing = tmp_path / "trade_summary.parquet"

        with pytest.raises(FileNotFoundError) as excinfo:
            require_chapter_inputs(
                {present: "05_itch_trading_activity", missing: "05_itch_trading_activity"}
            )

        assert "trades.parquet" not in str(excinfo.value)

    def test_a_directory_input_counts_as_present(self, tmp_path: Path) -> None:
        # 中文说明
        # 01_itch_parser 生成一个按消息类型分区的目录。
        """01_itch_parser produces a directory of per-message-type partitions."""
        messages = tmp_path / "messages"
        messages.mkdir()

        require_chapter_inputs({messages: "01_itch_parser"})


# -----------------------------------------------------------------------------
# registry_readonly_uri
# -----------------------------------------------------------------------------


def _wal_registry(directory: Path) -> Path:
    # 中文说明
    # 按案例研究中的做法，写入一个采用 WAL 模式、含一行已提交记录的注册表。
    """Write a WAL-mode registry with one committed row, as the case studies do."""
    path = directory / "registry.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE training_runs (config_name TEXT)")
        db.execute("INSERT INTO training_runs VALUES ('ols')")
        db.commit()
    return path


def _unwritable(directory: Path) -> None:
    # 中文说明
    # 按 scripts/download_artifacts.py 安装产物包时的做法，清除写权限位。
    """Strip the write bits the way scripts/download_artifacts.py installs a bundle."""
    for path in [directory, *directory.rglob("*")]:
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


class TestRegistryReadonlyUri:
    def test_a_live_registry_is_read_through_the_write_ahead_log(self, tmp_path: Path) -> None:
        # 中文说明
        # 读取方建立连接后提交的行存放在 -wal 文件中，而非数据库主文件中。
        """A row committed after the reader connects is in the -wal file, not the main file."""
        registry = _wal_registry(tmp_path)
        with closing(sqlite3.connect(registry)) as writer:
            reader = sqlite3.connect(registry_readonly_uri(registry), uri=True)
            with closing(reader):
                writer.execute("INSERT INTO training_runs VALUES ('ridge')")
                writer.commit()

                names = {row[0] for row in reader.execute("SELECT config_name FROM training_runs")}

        assert names == {"ols", "ridge"}

    def test_a_live_registry_connection_cannot_write(self, tmp_path: Path) -> None:
        registry = _wal_registry(tmp_path)

        with (
            closing(sqlite3.connect(registry_readonly_uri(registry), uri=True)) as reader,
            pytest.raises(sqlite3.OperationalError),
        ):
            reader.execute("INSERT INTO training_runs VALUES ('gbm')")

    def test_a_question_mark_in_the_path_is_not_read_as_uri_syntax(self, tmp_path: Path) -> None:
        # 中文说明
        # 直接用 f 字符串拼接会使路径在 `?` 处被截断，从而打开另一个文件，或根本打不开文件。
        """A raw f-string would end the path at the `?` and open a different file, or none."""
        awkward = tmp_path / "run?log#1"
        awkward.mkdir()
        registry = _wal_registry(awkward)

        with closing(sqlite3.connect(registry_readonly_uri(registry), uri=True)) as reader:
            names = {row[0] for row in reader.execute("SELECT config_name FROM training_runs")}

        assert names == {"ols"}

    def test_an_installed_bundle_is_readable_from_an_unwritable_tree(self, tmp_path: Path) -> None:
        # 中文说明
        # 除非明确告知读取方文件不会改变，否则 WAL 读取方必须创建 -shm 辅助文件。
        """A WAL reader must create the -shm sidecar unless told the file cannot change."""
        run_log = tmp_path / "run_log"
        run_log.mkdir()
        registry = _wal_registry(run_log)
        _unwritable(run_log)

        try:
            with closing(sqlite3.connect(registry_readonly_uri(registry), uri=True)) as reader:
                names = {row[0] for row in reader.execute("SELECT config_name FROM training_runs")}
        finally:
            for path in [run_log, *run_log.rglob("*")]:
                path.chmod(path.stat().st_mode | stat.S_IWUSR)

        assert names == {"ols"}
