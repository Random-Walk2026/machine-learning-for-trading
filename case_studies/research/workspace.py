from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from case_studies.utils.runtime import source_commit
from scripts.create_experiment import create_experiment
from utils.paths import REPO_ROOT

from .contracts import ExecutionTier

if TYPE_CHECKING:
    from .catalog import BacktestCatalog, PredictionCatalog
    from .causal import CausalRequest
    from .labels import LabelCatalog
    from .models import ModelRequest
    from .recovery import ExecutionLedger
    from .results import ResultsCatalog
    from .strategy import Strategy


_ACTIVE_OUTPUT_ROOT: Path | None = None


def default_release_root() -> Path:
    # 中文说明
    # 调用方未指定发布目录树时，研究默认读取的发布目录树。
    #
    # 读者和生产运行默认都使用 ``REPO_ROOT``。对于干净的检出副本，这就是全部情况，因为其中不存在 ``case_studies/<case study>/run_log``。
    #
    # ``ML4T_RELEASE_ROOT`` 可以覆盖这个默认值，测试框架会设置该变量。在维护者的工作树中，同一路径是指向 ``~/ml4t/artifacts`` 内部的符号链接。因此，如果测试框架通过 ``REPO_ROOT`` 解析正式数据的读取路径，就会把本机已发布的目录记录叠加到隔离工作区上。用刚填入测试数据的 fx_pairs 夹具实测，工作区只有 23 行目录记录，读取结果却有 749 行。CI 运行器没有这样的符号链接，只会读到预先填入的 23 行。同样的代码读到了不同的行，而推送前实际运行测试套件的本地环境恰恰没有完全隔离。因此，本地通过不能作为 CI 会通过的证据，本地失败也不能作为 CI 会失败的证据。
    #
    # 让这个变量指向与检出副本结构相同的目录树，两边读到的结果就会一致。这只改变调用方未明确指定时会得到哪棵发布目录树。“正式”的含义没有改变：已发布的目录记录仍会叠加到工作区上，这正是 ``test_workspace_overlay_restarts_without_copying_release_run_log`` 锁定的行为约定。
    """The released tree a study reads when its caller names none.

    ``REPO_ROOT`` for a reader and for production, and that is the whole answer for a
    clean checkout, where ``case_studies/<case study>/run_log`` does not exist.

    ``ML4T_RELEASE_ROOT`` overrides it, and the test harness is what sets it. In a
    maintainer worktree that same path is a symlink into ``~/ml4t/artifacts``, so a
    harness run resolving its canonical reads through ``REPO_ROOT`` overlays the
    machine's published catalog onto an isolated workspace - measured on a freshly
    seeded fx_pairs fixture as 749 catalog rows where the workspace held 23 - while a CI
    runner, which has no such symlink, reads the seeded 23 and nothing else. Same code,
    different rows, and the environment where the suite is actually exercised before a
    push is the one that is not hermetic: a local pass is then not evidence of a CI pass
    and a local failure is not evidence of a CI failure.

    Pointing this at a checkout-shaped tree is what makes the two agree. It is not a
    change to what "canonical" means - the released catalog is still overlaid onto a
    workspace, which is the contract ``test_workspace_overlay_restarts_without_copying_release_run_log``
    pins - only to which released tree an unqualified caller gets.
    """
    named = os.environ.get("ML4T_RELEASE_ROOT")
    return Path(named).expanduser().resolve() if named else REPO_ROOT


def _resolve_release_root(named: str | Path | None) -> Path:
    # 中文说明
    # 显式指定的发布根目录优先级最高，其次是环境变量指定的值，最后是 REPO_ROOT。
    """An explicit release root wins over the environment, which wins over REPO_ROOT."""
    if named is None:
        return default_release_root()
    return Path(named).expanduser().resolve()


def _resolve_entry_point(named: str | None) -> str | None:
    # 中文说明
    # 显式指定的入口点优先于运行器在 `ML4T_ENTRY_POINT` 中指定的入口点。
    #
    # 优先级与 `_resolve_release_root` 相同，原因也相同：调用方最清楚入口点，环境变量也能提供一定信息，两者的值都无需推断。
    #
    # 启动器负责设置这个变量，因为内核无法自行确定入口点。在 papermill 下，实际执行的是临时 `.ipynb` 文件，`__file__` 不存在，内核收不到有关原笔记本的任何信息。2026-09-12 的实测证实了这一点：在一次 papermill 运行中，分别在 `os.environ`、`globals()` 和 `dir()` 中查找 `PAPERMILL_*`，三处结果都为空。因此，恰恰在需要确定入口点时，遍历调用栈却会得到错误答案，所以这个字段要显式指定。`nb-run.sh` 和 `tests/pm_helpers.run_notebook` 在启动时都知道不含扩展名的文件名，因此会直接传入它。
    #
    # 该值统一为不含扩展名的文件名：去掉目录部分以及 `.py` 或 `.ipynb` 后缀，因此 `case_studies/etfs/08_tabular_dl.py` 和 `08_tabular_dl` 得到的记录相同。注册表里已经混用了两种写法，例如 `nasdaq100_microstructure` 中既有 `14_backtest.py`，也有 `06_linear`。如果一列中的值有时带扩展名，每次查询都得处理后缀。
    """An explicit entry point wins over the one the runner named in `ML4T_ENTRY_POINT`.

    Same precedence as `_resolve_release_root`, and for the same reason: the caller knows best,
    the environment knows something rather than nothing, and neither is inferred.

    The launcher sets the variable because the kernel cannot find the answer for itself. Under
    papermill the executing file is a temporary `.ipynb`, `__file__` is absent, and nothing about
    the notebook reaches the kernel - measured 2026-09-12 by probing a papermill run for
    `PAPERMILL_*` in `os.environ`, in `globals()` and in `dir()`: all three empty. A frame walk is
    therefore wrong exactly where the answer is needed, which is why the field is stated rather
    than inferred. `nb-run.sh` and `tests/pm_helpers.run_notebook` both know the stem when they
    launch, so they say it.

    The value is normalized to a stem: a directory part and a `.py` or `.ipynb` suffix are
    dropped, so `case_studies/etfs/08_tabular_dl.py` and `08_tabular_dl` record the same thing.
    Registries already hold both spellings - `nasdaq100_microstructure` carries a `14_backtest.py`
    beside its `06_linear` - and a column that sometimes has an extension is a column every query
    has to strip.
    """
    if named is None:
        named = os.environ.get("ML4T_ENTRY_POINT")
    if not named:
        return None
    stem = Path(named).name
    for suffix in (".py", ".ipynb"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem or None


def _release_manifest_digest(case_dir: Path) -> str:
    release_manifest = case_dir / "run_log" / ".release" / "SHA256SUMS"
    if release_manifest.exists():
        return hashlib.sha256(release_manifest.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for path in sorted(p for p in case_dir.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(case_dir)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _source_commit(release_root: Path) -> str:
    # 中文说明
    # 生成研究基线所依据的提交，附带工作树标记。
    #
    # `case_studies/utils/causal.py:1338` 将此值复制到因果分析运行的运行时溯源记录的 `source_commit` 字段中，因此它与模型运行器以相同方式标明来源，也带有相同的标记。
    """The commit a research baseline was cut from, with a worktree marker.

    `case_studies/utils/causal.py:1338` copies this into the `source_commit` field of a
    causal run's runtime provenance, so it is the same claim the model runners make and
    carries the same marker.
    """
    return source_commit(release_root)


def _clear_root_sensitive_caches() -> None:
    from case_studies.utils import backtest_loaders, cv_window
    from case_studies.utils.registry import specs
    from utils import artifact_specs

    for cached in (
        artifact_specs._load_setup_config_cached,
        artifact_specs._load_market_data_spec_cached,
        artifact_specs._load_label_spec_cached,
        artifact_specs._load_feature_spec_cached,
        cv_window._load_setup_yaml,
        cv_window._fold_splits,
        cv_window._holdout_window,
        backtest_loaders._load_backtest_preset_config,
        backtest_loaders._load_case_setup_yaml,
    ):
        cached.cache_clear()
    specs._CONFIG_DIR = None


def _resolved_directory_symlink(path: Path) -> Path | None:
    if not path.is_symlink():
        return None
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def _ensure_input_link(preview_case: Path, source: Path) -> None:
    # 中文说明
    # 让 `<preview>/<name>` 指向当前活动研究的输入目录。
    #
    # 该链接归当前活动的研究使用，因此遇到前一项研究留下的链接时，会更新其指向。过去遇到这种情况会抛出异常，导致第二项研究使用同一工作区进行预览时无法激活。拒绝更新并不更安全：保留过时的链接会让预览以当前研究的名义读取前一项研究的标签。下方的 `_ensure_config_link` 对 `config` 也采用了更新链接的做法，原来的缺陷就在于两处处理不一致。
    """Point `<preview>/<name>` at the active study's input directory.

    The link belongs to whichever study is currently active, so a link left by a previous
    study is repointed rather than refused. This used to raise, which made a second study
    previewing into one workspace fail on activation - and refusing was never the safer
    half: leaving the stale link would have had the preview read the previous study's
    labels under the current study's name. `_ensure_config_link` below reached the same
    conclusion for `config`, and the two disagreeing was the defect.
    """
    resolved = source.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"preview input is not a directory: {source}")
    link = preview_case / source.name
    if _resolved_directory_symlink(link) == resolved:
        return
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise ValueError(f"preview input path must be a directory symlink: {link}")
    link.symlink_to(resolved, target_is_directory=True)


def _ensure_config_link(link: Path, source: Path) -> None:
    resolved = source.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"preview config is not a directory: {source}")
    if _resolved_directory_symlink(link) == resolved:
        return
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        if not link.is_dir():
            raise ValueError(f"preview config path is not a directory: {link}")
        backup = link.with_name(f".{link.name}.{uuid.uuid4().hex}.stale")
        link.rename(backup)
        try:
            link.symlink_to(resolved, target_is_directory=True)
        except Exception:
            backup.rename(link)
            raise
        shutil.rmtree(backup)
        return
    link.symlink_to(resolved, target_is_directory=True)


@dataclass(frozen=True)
class Study:
    case_study: str
    root: Path
    release_root: Path
    output_root: Path | None
    read_only: bool
    manifest: dict
    # 打开本研究的笔记本。本研究登记的每次训练运行都会记录它，以便通过注册表查明“这条记录是哪个笔记本写入的”。这个值要显式指定：在 papermill 下，实际执行的是临时 .ipynb 文件，`__file__` 甚至可能根本不存在，因此恰恰在需要确定入口点时，遍历调用栈却会得到错误答案。唯一的变化是谁来指定这个值：如果笔记本传入了入口点，就使用它传入的值，否则由运行器通过 `ML4T_ENTRY_POINT` 指定。参见 `_resolve_entry_point`。
    entry_point: str | None = None
    # 打开本研究时指定的执行层级，直接保存，无需重新推导。`ML4T_OUTPUT_DIR` 在整个进程内生效，`activate` 从不清除它。因此，凡是从环境变量读取层级的代码，原本想问的是“这项研究是否为预览”，实际得到的却是“这个进程中是否有任何预览处于活动状态”。只要同一进程持有两项研究，这两个问题就有区别，而且两个方向都可能误判，见此次修复的两处故障。
    execution_tier: ExecutionTier = ExecutionTier.CANONICAL

    # 仅由 `Study.at` 设置。此时，已发布的案例目录是传给研究的唯一根目录，无法从 `release_root` 推导出来：它可以是测试夹具的根目录，也可以是 `<repo>/case_studies/<name>` 以外的任何输出目录。
    release_case_dir: Path | None = None

    @classmethod
    def at(
        cls,
        case_dir: str | Path,
        *,
        case_study: str | None = None,
        entry_point: str | None = None,
    ) -> Study:
        # 中文说明
        # 基于单一注册表根目录创建只读研究，创建时从不激活它。
        #
        # 其他所有入口最终都会调用 `activate()`，改写整个进程的 `ML4T_OUTPUT_DIR`，并清除依赖根目录的缓存。对于*生成*结果的笔记本，这正是目的所在：它决定结果写到哪里。对于只读取数据的笔记本，这却会在没有提示的情况下，把此后每一次路径查找都转到另一个案例目录，偏离笔记本已解析出的目录。`open_study(execution_tier="preview")` 更会把查找转到 `.preview/<case>`，那里新建的注册表是空的。分析笔记本指向那里时不会报错，只会给出一份没有数据的报告。
        #
        # 这个入口接受调用方已经解析出的目录，只针对其中的注册表提供数据：`root` 和 `release_case_root` 都是 `case_dir`，因此 `OfficialPopulation.one` 和 `Result.open` 都只读取该注册表。
        """A read-only study over one registry root, which never activates.

        Every other way in ends in `activate()`, which rewrites `ML4T_OUTPUT_DIR` process-wide
        and clears the root-sensitive caches. For a notebook that *produces* results that is the
        point - it decides where writes land. For one that only reads, it silently moves every
        subsequent path lookup to a different case directory than the one the notebook resolved,
        and `open_study(execution_tier="preview")` moves it to `.preview/<case>`, whose registry
        is created empty. An analysis notebook pointed there does not fail; it reports on nothing.

        This form takes the directory the caller already resolved and answers for that registry
        alone: `root` and `release_case_root` are both `case_dir`, so `OfficialPopulation.one`
        and `Result.open` read it and nothing else.
        """
        case_dir = Path(case_dir).expanduser().resolve()
        entry_point = _resolve_entry_point(entry_point)
        return cls(
            case_study=case_study or case_dir.name,
            root=case_dir,
            release_root=REPO_ROOT,
            output_root=None,
            read_only=True,
            manifest={
                "schema_version": 1,
                "case_study": case_study or case_dir.name,
                "single_root": str(case_dir),
            },
            entry_point=entry_point,
            release_case_dir=case_dir,
        )

    @classmethod
    def open(
        cls,
        case_study: str,
        workspace: str | Path | None = None,
        *,
        release_root: str | Path | None = None,
        entry_point: str | None = None,
        execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    ) -> Study:
        execution_tier = ExecutionTier(execution_tier)
        release_root = _resolve_release_root(release_root)
        entry_point = _resolve_entry_point(entry_point)
        release_case_dir = release_root / "case_studies" / case_study
        if not release_case_dir.is_dir():
            raise FileNotFoundError(f"Unknown released case study: {release_case_dir}")

        if workspace is None:
            study = cls(
                case_study=case_study,
                root=release_case_dir,
                release_root=release_root,
                output_root=None,
                read_only=True,
                manifest={
                    "schema_version": 1,
                    "case_study": case_study,
                    "baseline_source_commit": _source_commit(release_root),
                    "baseline_manifest_sha256": _release_manifest_digest(release_case_dir),
                },
                entry_point=entry_point,
                execution_tier=execution_tier,
            )
            study.activate()
            return study

        output_root = Path(workspace).expanduser().resolve()
        target = output_root / case_study
        manifest_path = target / ".study.json"
        if target.exists():
            if not manifest_path.is_file():
                isolated_root = os.environ.get("ML4T_OUTPUT_DIR")
                may_adopt = (
                    isolated_root is not None
                    and Path(isolated_root).expanduser().resolve() == output_root
                    and not target.is_symlink()
                    and (target / "config").is_dir()
                )
                if not may_adopt:
                    raise ValueError(f"Existing workspace has no .study.json manifest: {target}")
                manifest = {
                    "schema_version": 1,
                    "case_study": case_study,
                    "baseline_source_commit": _source_commit(release_root),
                    "baseline_manifest_sha256": _release_manifest_digest(release_case_dir),
                    "created_at": datetime.now(UTC).isoformat(),
                    "adopted_output_root": True,
                }
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            else:
                manifest = json.loads(manifest_path.read_text())
            if manifest.get("schema_version") != 1 or manifest.get("case_study") != case_study:
                raise ValueError(f"Invalid workspace manifest: {manifest_path}")
        else:
            manifest = {
                "schema_version": 1,
                "case_study": case_study,
                "baseline_source_commit": _source_commit(release_root),
                "baseline_manifest_sha256": _release_manifest_digest(release_case_dir),
                "created_at": datetime.now(UTC).isoformat(),
            }
            create_experiment(
                case_study,
                output_root,
                repo_root=release_root,
                manifest=manifest,
                include_release_run_log=False,
            )
        study = cls(
            case_study=case_study,
            root=target,
            release_root=release_root,
            output_root=output_root,
            read_only=False,
            manifest=manifest,
            entry_point=entry_point,
            execution_tier=execution_tier,
        )
        from case_studies.utils.registry.store import _open_registry

        _open_registry(target).close()
        study.activate()
        return study

    @classmethod
    def regenerate(
        cls,
        case_study: str,
        *,
        release_root: str | Path | None = None,
        entry_point: str | None = None,
    ) -> Study:
        # 中文说明
        # 打开指向正式生成产物的链接，供维护者重新生成这些产物。
        """Open the canonical generated-artifact links for maintainer regeneration."""
        release_root = _resolve_release_root(release_root)
        entry_point = _resolve_entry_point(entry_point)
        _refuse_incidental_regeneration(release_root)
        case_dir = release_root / "case_studies" / case_study
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Unknown released case study: {case_dir}")
        generated = (case_dir / "features", case_dir / "labels", case_dir / "run_log")
        invalid = [path for path in generated if _resolved_directory_symlink(path) is None]
        if invalid:
            raise PermissionError(
                f"canonical regeneration requires generated-artifact directory symlinks: {invalid}"
            )
        study = cls(
            case_study=case_study,
            root=case_dir,
            release_root=release_root,
            output_root=case_dir.parent,
            read_only=False,
            entry_point=entry_point,
            manifest={
                "schema_version": 1,
                "case_study": case_study,
                "baseline_source_commit": _source_commit(release_root),
                "baseline_manifest_sha256": _release_manifest_digest(case_dir),
                "regeneration": True,
            },
        )
        study.activate()
        return study

    def activate(self, execution_tier: str | ExecutionTier | None = None) -> Path:
        global _ACTIVE_OUTPUT_ROOT
        tier = self.execution_tier if execution_tier is None else ExecutionTier(execution_tier)
        if self.read_only:
            # 通过设置环境变量，让路径辅助函数指向当前研究对应的根目录。`get_case_study_dir` 读取 `ML4T_OUTPUT_DIR`，变量缺失时会回退到仓库自身的 `case_studies/`。过去清除该变量后，在进程余下的运行期间，所有路径查找都会从调用方已解析出的目录转向仓库，包括 `LabelCatalog.get` 对标签产物的查找。输出根目录被重定向时，仓库中的那个目录是空的，因此程序报的是产物缺失，根目录已经改变这一原因却看不出来。sp500_equity_option_analytics 的 20_strategy_analysis 就曾在执行潜在因子留出集钩子时因此失败。
            #
            # `get_case_study_dir` 按 `ML4T_OUTPUT_DIR / case_study` 拼接路径，因此只有当根目录确实以案例研究命名时，才将该变量设为根目录的父目录。如果名称不符，就保留变量的当前值：调用方设置的值总比回退到仓库更接近正确位置。
            if self.root.name == self.case_study:
                output_root = self.root.parent
                if output_root != _ACTIVE_OUTPUT_ROOT:
                    os.environ["ML4T_OUTPUT_DIR"] = str(output_root)
                    _ACTIVE_OUTPUT_ROOT = output_root
            _clear_root_sensitive_caches()
            return self.root

        base_output_root = self.output_root
        assert base_output_root is not None
        output_root = base_output_root
        if tier is ExecutionTier.PREVIEW:
            output_root = output_root / ".preview"
            preview_case = output_root / self.case_study
            preview_case.mkdir(parents=True, exist_ok=True)
            _ensure_config_link(preview_case / "config", self.root / "config")
            shared_config = base_output_root / "config"
            if shared_config.exists():
                _ensure_config_link(output_root / "config", shared_config)
            # `benchmark` 与标签和特征一并链接，因为它们都是已提交到仓库的只读输入，阶段 06 及之后的笔记本都不会写入这些输入。九个案例研究都附带这样的基准。缺少这个链接时，`benchmark_dir` 会解析到预览根目录下，`load_benchmark_metrics` 返回 None，`load_benchmark_returns` 返回空数据帧。于是，`20_strategy_analysis` 在尝试将选定的策略与基线比较时会失败，尽管基线就在磁盘上，只隔一个目录。建好链接后，该笔记本才能实际参加冒烟测试，无须因目录结构而豁免。
            for name in ("labels", "features", "benchmark"):
                source = self.root / name
                if source.exists():
                    _ensure_input_link(preview_case, source)
            from case_studies.utils.registry.store import _open_registry

            _open_registry(preview_case).close()
        if output_root != _ACTIVE_OUTPUT_ROOT:
            os.environ["ML4T_OUTPUT_DIR"] = str(output_root)
            _ACTIVE_OUTPUT_ROOT = output_root
        _clear_root_sensitive_caches()
        return output_root / self.case_study

    def storage_root(self, execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL) -> Path:
        tier = ExecutionTier(execution_tier)
        if tier is ExecutionTier.PREVIEW:
            if self.read_only:
                raise PermissionError("read-only release cannot create preview results")
            assert self.output_root is not None
            return self.output_root / ".preview" / self.case_study
        return self.root

    def require_writable(self) -> None:
        if self.read_only:
            raise PermissionError("released baseline is read-only; open a workspace to write")

    @property
    def labels(self) -> LabelCatalog:
        from .labels import LabelCatalog

        return LabelCatalog(self)

    @property
    def results(self) -> ResultsCatalog:
        from .results import ResultsCatalog

        return ResultsCatalog(self)

    @property
    def predictions(self) -> PredictionCatalog:
        from .catalog import PredictionCatalog

        return PredictionCatalog(self)

    @property
    def backtests(self) -> BacktestCatalog:
        from .catalog import BacktestCatalog

        return BacktestCatalog(self)

    @property
    def release_root_is_immutable(self) -> bool:
        # 中文说明
        # 在本研究打开期间，是否可以保证已发布的案例目录不会改变。
        #
        # 发布根目录是一个检出副本，因此读取方可以告知 SQLite 文件不可变，从而跳过加锁。`Study.at` 的根目录则可以是调用方指定的任意目录，其中的文件仍可能被写入。此时承诺文件不可变并不属实，按这一假设读取数据可能会漏掉构建研究对象后提交的行。
        """Whether the released case directory is guaranteed not to change while this is open.

        A released root is a checkout, so a reader may tell SQLite the file is immutable and
        skip locking. A `Study.at` root is whatever directory the caller named and can still be
        written - so that promise would be false, and a read under it can miss rows committed
        after the study was constructed.
        """
        return self.release_case_dir is None

    @property
    def release_case_root(self) -> Path:
        if self.release_case_dir is not None:
            return self.release_case_dir
        return self.release_root / "case_studies" / self.case_study

    @property
    def executions(self) -> ExecutionLedger:
        from .recovery import ExecutionLedger

        return ExecutionLedger(self)

    def strategy(self, **request) -> Strategy:
        from .strategy import Strategy

        return Strategy.from_request(self, request)

    def model(self, **request) -> ModelRequest:
        from .models import ModelRequest

        return ModelRequest.from_request(self, request)

    def causal(self, **request) -> CausalRequest:
        from .causal import CausalRequest

        return CausalRequest.from_request(self, request)


def _refuse_incidental_regeneration(release_root: Path) -> None:
    # 中文说明
    # 由测试运行器控制执行时，禁止走原地重新生成产物的生产流程。
    #
    # `Study.regenerate` 通过生成产物的符号链接写入数据，因此在维护者的工作树中，它会写入 `~/ml4t/artifacts/case_studies/<cs>/run_log/registry.db`，即已发布的注册表。对于生产运行，这是正确的行为；对于测试，后果却很严重。2026-08-16，`fx_pairs` 的 13-16 阶段在一次测试运行中向已发布的注册表写入了 269 条 `backtest_runs` 记录、13 条 `official_populations` 记录和一个候选集。其中一个总体在**尚不完整**时就以不可变的名称冻结，导致无法再用该名称重新运行。
    #
    # `population.py` 中的 `_refuse_preview_activation` 防范的是相反的情况，即预览运行访问正式存储。此前缺少的是本方向的对应防护。`require_writable` 起不到这个作用，因为生产研究按设计就允许写入。
    #
    # 判断依据是**解析后**的根目录，传入方式无关紧要。最初的实现检查调用方是否传入了根目录，却恰好在唯一需要防护的路径上失效：`open_study` 在调用 `Study.regenerate` 前就已解析出默认值，所以参数到达这里时绝不会是 None，防护函数每次都直接返回。凡是确实要测试重新生成功能的测试，都会在 `tmp_path` 下准备自己的发布目录树，因此用到的并非本仓库。由测试运行器执行时，无论从哪个入口调用，只要根目录解析为检出副本本身，就会造成破坏。
    """Refuse the in-place production path when a test runner is in control.

    `Study.regenerate` writes through the generated-artifact symlinks, so in a maintainer
    worktree it writes `~/ml4t/artifacts/case_studies/<cs>/run_log/registry.db` - the published
    registry. That is correct for a production run and catastrophic for a test: on 2026-08-16 a
    test run of `fx_pairs` 13-16 wrote 269 `backtest_runs`, 13 `official_populations` and a
    candidate set into the published registry, and one of those populations froze **incomplete**
    under a name that is immutable, blocking re-runs under it.

    `_refuse_preview_activation` in `population.py` guards the mirror-image case, a preview run
    reaching canonical storage. This is the direction that had no counterpart.
    `require_writable` is not it: the production study is writable by design.

    The discriminator is the **resolved** root, not how it arrived. Testing whether the caller
    passed one is what the first version of this did, and it was dead on the only path that
    matters: `open_study` resolves the default before calling `Study.regenerate`, so the
    argument is never None by the time it lands here and the guard returned every time. Every
    test that legitimately regenerates seeds its own release tree under `tmp_path` and is
    therefore not this repository; a call that resolves to the checkout itself under a test
    runner is the destructive one, whichever entry point it came through.
    """
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if release_root != default_release_root():
        return
    raise PermissionError(
        "canonical in-place regeneration is refused under a test runner: it writes the "
        "published registry through the generated-artifact symlinks. Seed a release tree and "
        "pass release_root, or open a workspace with open_study(workspace=...)."
    )


def _resolve_preview_workspace(workspace: str | Path) -> Path:
    # 中文说明
    # 将以相对路径指定的预览工作区放在检出副本之外。
    #
    # 预览会在指定位置写入一个注册表、一个 `config` 符号链接和一棵 `.preview/` 目录树。笔记本从仓库根目录运行，因此，如果相对于调用方的当前工作目录解析一个单独的名称，这些内容就会全部落入仓库根目录。2026-09-06，五个绝对路径符号链接和一个 268K 的注册表就是这样进入了一个分支。绝对路径是调用方自己的选择，按原值使用；相对路径则以仓库之外的目录为基准进行解析，这样就无须依赖任何 `.gitignore` 规则来排除这些内容。
    """Place a relative preview workspace outside the checkout.

    A preview writes a registry, a `config` symlink and a `.preview/` tree under whatever it is
    given. Notebooks run from the repo root, so resolving a bare name against the caller's cwd
    puts all of that in the repo root: five absolute symlinks and a 268K registry reached a
    branch that way on 2026-09-06. An absolute path is the caller's own choice and is taken as
    given; a relative one is resolved against a root that is not the repository, so no
    `.gitignore` rule has to be load-bearing for it.
    """
    path = Path(workspace).expanduser()
    if path.is_absolute():
        return path.resolve()
    declared = os.environ.get("ML4T_PREVIEW_ROOT")
    base = (
        Path(declared).expanduser() if declared else Path.home() / "ml4t" / "artifacts" / "preview"
    )
    return (base / path).resolve()


def read_only_study(
    case_study: str,
    *,
    workspace: str | Path | None = None,
    execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    release_root: str | Path | None = None,
    entry_point: str | None = None,
) -> Study:
    # 中文说明
    # 供报告笔记本按其执行层级读取的只读研究。
    #
    # 不登记任何记录的笔记本不得通过 :func:`open_study` 打开研究，因为该函数中的每条路径最终都会调用 :meth:`Study.activate`，改写 ``ML4T_OUTPUT_DIR``，影响进程余下的运行。:meth:`Study.at` 不会这样做，但需要传入根目录。在有这个函数之前，笔记本没有办法指定一次*缩减规模*运行的根目录：`storage_root` 不允许为只读研究取得预览路径，因此只能把 `.preview` 直接写进笔记本，让它依赖本不必知道的目录布局。
    #
    # 正因如此，分析笔记本一直未被纳入冒烟测试流程。`smoke-chain.sh` 会跳过所有没有 ``WORKSPACE`` 参数的笔记本，因为无法重定向输出的笔记本会直接写入正式产物存储。2026-09-07，它就曾这样覆盖了 fx_pairs 的 `model_based.parquet`。报告笔记本没有需要重定向的输出，但仍需要这个参数来指明要读取哪个注册表。
    #
    # 预览目录的位置与 :meth:`Study.activate` 一致：在输出根目录后先追加 ``.preview``，再追加案例研究名称。`test_read_only_study_agrees_with_activation` 确保两处做法保持一致。
    """The read-only study a reporting notebook should read for its tier.

    A notebook that registers nothing must not go through :func:`open_study`, because every
    route there ends in :meth:`Study.activate`, which rewrites ``ML4T_OUTPUT_DIR`` for the rest
    of the process. :meth:`Study.at` is the form that does not, but it takes a root, and until
    this existed a notebook had no way to name the root of a *reduced* run: `storage_root`
    refuses a preview path on a read-only study, so the alternative was to spell `.preview`
    into the notebook and couple it to a layout it has no business knowing.

    That is what kept the analysis notebooks out of the smoke chain. `smoke-chain.sh` skips any
    notebook with no ``WORKSPACE`` parameter, because a notebook whose outputs cannot be
    redirected writes onto the canonical artifact store - it overwrote fx_pairs'
    `model_based.parquet` that way on 2026-09-07. A reporting notebook has nothing to redirect
    and still needs the parameter, to say which registry it is reading.

    The preview placement mirrors :meth:`Study.activate`, which appends ``.preview`` to the
    output root before the case-study name. `test_read_only_study_agrees_with_activation`
    holds the two together.
    """
    tier = ExecutionTier(execution_tier)
    if workspace is None:
        root = _resolve_release_root(release_root) / "case_studies" / case_study
    else:
        root = _resolve_preview_workspace(workspace)
        if tier is ExecutionTier.PREVIEW:
            root = root / ".preview"
        root = root / case_study
    study = Study.at(root, case_study=case_study, entry_point=entry_point)
    # `Study.at` 的设计目的并不排斥激活只读研究。激活操作的只读分支不会向输出根目录写入任何内容，也不会移动任何内容：它让 `ML4T_OUTPUT_DIR` 指向本研究已经在使用的根目录，并清除以该根目录为键的缓存。
    #
    # 如果不激活，同一个笔记本就会同时使用两个根目录。`study` 读取上面解析出的根目录，而凡是接收案例研究*名称*而非研究对象的辅助函数，包括 `load_all_metrics`、`load_predictions` 和所有最终会调用 `get_case_study_dir` 的函数，都会通过 `ML4T_OUTPUT_DIR` 解析路径，读取正式注册表。2026-09-09 的实测中，nasdaq100_microstructure 的 `13_model_analysis` 读取了一个含有 126 个已评分预测集的冒烟测试工作区，随后调用 `load_all_metrics` 查询这些预测集的指标，得到的却是正式注册表中的零条记录。这次抛出了异常，还算是好的情况；如果两边都非空，同样的路径分歧就会导致程序在毫无提示的情况下，把一个注册表的目录记录与另一个注册表的指标进行比较。
    study.activate()
    return study


def open_study(
    case_study: str,
    *,
    execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    workspace: str | Path | None = None,
    release_root: str | Path | None = None,
    entry_point: str | None = None,
) -> Study:
    # 中文说明
    # 按执行层级打开笔记本应使用的研究。
    #
    # 正式执行时，如果没有指定工作区，就会原地重新生成案例研究自身的产物，这就是生产流程。正式执行时*指定了*工作区，则以完整规模执行同样的计算，并将结果写入隔离的注册表。这样的演练可以与已发布的结果对照，也不会损坏已发布的结果。预览读取相同的输入，只向 ``workspace`` 写入，并且必须声明为降低运行成本而做了哪些缩减。
    """Open the study a notebook should execute against for its tier.

    Canonical execution with no workspace regenerates the case study's own artifacts in place, and
    is the production path. Canonical execution *with* a workspace is the same computation at full
    scale writing to an isolated registry - a rehearsal that can be compared against the published
    result without being able to damage it. Preview reads the same inputs, writes only to
    ``workspace``, and must declare the reductions that make it cheap.
    """
    tier = ExecutionTier(execution_tier)
    release_root = _resolve_release_root(release_root)
    # 这里和下方的构造方法都会解析入口点，因为隔离预览分支直接构建 `Study`，不会调用那些构造方法。
    entry_point = _resolve_entry_point(entry_point)
    if tier is ExecutionTier.CANONICAL:
        if workspace is None:
            return Study.regenerate(case_study, release_root=release_root, entry_point=entry_point)
        return Study.open(
            case_study,
            workspace=workspace,
            release_root=release_root,
            entry_point=entry_point,
        )

    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    workspace = _resolve_preview_workspace(workspace)
    case_dir = release_root / "case_studies" / case_study
    generated = tuple(case_dir / name for name in ("features", "labels", "run_log"))
    linked = all(path.is_symlink() for path in generated)
    # 记录本次执行走了哪个分支。两个分支从不同位置读取输入，实际执行哪个分支取决于检出副本的目录结构，调用方并未指定：维护者的工作树通过符号链接让生成目录指向共享产物，并就地读取；CI 检出副本使用实际目录，并将工作区用作研究根目录。两种做法都正确。问题在于运行时不记录所走的分支：这样一来，同一个笔记本在两种环境下报告的输入不同，日志中却没有任何信息可以区分这两种情况。
    # 显示文字：open_study(`{case_study}`)：`{case_dir}` 下的生成目录为
    # 显示文字：符号链接 - 就地读取输入，写入重定向到工作区
    # 显示文字：实际目录 - 工作区即研究根目录
    print(
        f"open_study({case_study}): generated directories under {case_dir} are "
        + (
            "symlinks - reading inputs in place, writes redirected to the workspace"
            if linked
            else "real directories - the workspace is the study root"
        )
    )
    if not linked:
        return Study.open(
            case_study,
            workspace=workspace,
            release_root=release_root,
            entry_point=entry_point,
            execution_tier=tier,
        )

    # 维护者的工作树通过符号链接让生成目录指向共享数据，而 `create_experiment` 无法复制这些数据。就地读取这些输入，并重定向所有写入操作。
    workspace.mkdir(parents=True, exist_ok=True)
    shared_config = workspace / "config"
    if not shared_config.exists():
        shared_config.symlink_to(release_root / "case_studies" / "config", target_is_directory=True)
    study = Study(
        case_study=case_study,
        root=case_dir,
        release_root=release_root,
        output_root=workspace,
        read_only=False,
        entry_point=entry_point,
        manifest={
            "schema_version": 1,
            "case_study": case_study,
            "baseline_source_commit": _source_commit(release_root),
            "preview_only": True,
        },
        execution_tier=tier,
    )
    study.activate()
    return study
