# 中文说明
# ML4T 测试套件的 pytest 夹具。
#
# 有两种运行模式：
# 1. CI（GHA）：ML4T_DATA_PATH 指向预先抽样的真实数据（来自私有仓库）。
#    populated_data_dir 直接返回该路径，无需合成数据。
# 2. 本地开发：ML4T_DATA_PATH 指向完整的生产数据或测试数据。
"""Pytest fixtures for ML4T test suite.

Two modes of operation:
1. CI (GHA): ML4T_DATA_PATH points to pre-subsampled real data (from private repo).
   populated_data_dir just returns that path — no synthetic data needed.
2. Local dev: ML4T_DATA_PATH points to full production data or test data.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests.preset_patches import _patch_presets_for_testing, _trim_label_configs

REPO_ROOT = Path(__file__).parent.parent

# 需要将 config/setup.yaml 预先复制到测试输出目录的案例研究 ID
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


# 由 ``seeded_output_dir`` 设置，以便下方逐个测试执行的还原逻辑识别会话
# 有意设置的值，避免将其撤销。
_SESSION_OUTPUT_DIR: str | None = None

# 会话启动时的 ``ML4T_OUTPUT_DIR``，在导入本模块时记录。
# 根目录下的 conftest 会在收集任何测试模块之前导入，
# 远早于任何测试主体或夹具有机会写入该变量的时候。
#
# ``seeded_output_dir`` 的作用域是整个会话，以前读取的是*当时的*环境，
# 所以哪个测试碰巧最先触发该夹具，就由哪个测试决定整个会话预填数据
# 并提供给其他测试使用的目录。到那时，该测试中作用域更大的夹具都已初始化，
# 而 ``restore_output_root`` 无法察觉它们的影响：它的作用域是单个函数，
# 记录的 ``before`` 是那些夹具运行后的值，还原时也就原样恢复了它们泄漏的状态。
# 因此，任何文件中的模块级或会话级夹具一旦写入 ``ML4T_OUTPUT_DIR``，
# 就会让整个会话都使用它自己的 ``tmp_path``，后续所有使用方都会
# 到已结束测试的临时目录树中查找产物。于是，某个测试在单独运行其文件时能通过，
# 此时却出现了“磁盘上存在，但报告缺失”的情况。
#
# 这种做法仍支持 CI 的正常用法：CI 在 pytest 启动前导出 ``ML4T_OUTPUT_DIR``
# （``.github/workflows/test.yml`` 在工作流级别设置该变量）。导入时该值已存在，
# 记录的正是这个值，因此 CI 使用的路径不变。
_STARTING_OUTPUT_DIR: str | None = os.environ.get("ML4T_OUTPUT_DIR")


def starting_output_dir() -> str | None:
    # 中文说明
    # 返回会话启动时的 ``ML4T_OUTPUT_DIR``；若启动时未设置，则返回 ``None``。
    """The ``ML4T_OUTPUT_DIR`` the session started with, or ``None`` where it started unset."""
    return _STARTING_OUTPUT_DIR


@pytest.fixture(autouse=True)
def restore_output_root():
    # 中文说明
    # 确保每个测试结束后，ML4T_OUTPUT_DIR 都不会继续指向该测试自己的 tmp_path。
    #
    # ``Study.activate()`` 为整个进程设置 ML4T_OUTPUT_DIR，并缓存所设置的根目录。
    # 这符合笔记本的需要，却使测试套件依赖运行顺序：最后一次执行激活操作的测试
    # 会让所有后续测试都在一个已被 pytest 删除的 tmp_path 下
    # 解析 ``config/setup.yaml``。
    #
    # 2026-08-24 的实测结果：单独运行 ``tests/test_sweep_config_seam.py`` 时有 22 项通过，
    # 在 ``tests/test_sp500_options_research.py`` 之后运行时则有 19 项失败，报错为
    # ``FileNotFoundError: .../test_official_population_is_sn0/workspace/
    # us_firm_characteristics/config/setup.yaml``。已有六个测试文件在模块级调用
    # ``os.environ.pop("ML4T_OUTPUT_DIR", None)`` 来防范这个问题。每处调用
    # 只能保护记得写上它的那个文件，而且只能防止先前运行的文件
    # 泄漏的状态影响该文件。
    #
    # 处理变量时还必须清除模块级缓存。如果请求的根目录与上次设置的相同，
    # ``activate()`` 就会跳过写入。因此，若只还原环境，
    # 下次激活同一根目录时，就会无声无息地
    # 跳过设置。
    """No test leaves ML4T_OUTPUT_DIR pointing at its own tmp_path.

    ``Study.activate()`` sets ML4T_OUTPUT_DIR for the whole process and caches the
    root it installed, which is what a notebook wants and what makes the test corpus
    order-dependent: the last test to activate leaves every later test resolving
    ``config/setup.yaml`` under a tmp_path pytest has since deleted.

    Measured on 2026-08-24: ``tests/test_sweep_config_seam.py`` passes 22 on its own
    and fails 19 when it runs after ``tests/test_sp500_options_research.py``, on
    ``FileNotFoundError: .../test_official_population_is_sn0/workspace/
    us_firm_characteristics/config/setup.yaml``. Six test files already carry a
    module-level ``os.environ.pop("ML4T_OUTPUT_DIR", None)`` against this; each one
    protects only the file that remembers to write it, and only against a leak from
    a file that ran earlier.

    The module-level cache has to be cleared with the variable. ``activate()`` skips
    the write when the root it is asked for equals the one it last installed, so
    restoring the environment alone leaves the next activation of the same root
    silently doing nothing.
    """
    before = os.environ.get("ML4T_OUTPUT_DIR")
    yield
    target = _SESSION_OUTPUT_DIR if _SESSION_OUTPUT_DIR is not None else before
    if os.environ.get("ML4T_OUTPUT_DIR") == target:
        return
    if target is None:
        os.environ.pop("ML4T_OUTPUT_DIR", None)
    else:
        os.environ["ML4T_OUTPUT_DIR"] = target
    # 仅在已导入 workspace 模块时处理；否则，访问该模块会让测试套件中的
    # 每个测试都引入 research 包。
    workspace = sys.modules.get("case_studies.research.workspace")
    if workspace is not None:
        workspace._ACTIVE_OUTPUT_ROOT = None
        workspace._clear_root_sensitive_caches()


def generated_env_contents(repo_root: Path, environ: Mapping[str, str]) -> str:
    # 中文说明
    # 根据当前环境确定生成的 ``.env`` 应包含哪些内容。
    #
    # 只写入明确选定的数据路径。如果此前未设置 ML4T_DATA_PATH，
    # ``sitecustomize.py`` 会将其设为 ``<repo>/data`` 并标记为默认值。
    # 将该值写入 ``.env`` 会使默认值变成显式设置，
    # ``_resolve_data_path()`` 就会在第 2 步直接返回它，
    # 从而遮蔽已包含数据的 test-data 仓库检出目录，导致在全新克隆的仓库中
    # 悄然跳过所有依赖数据的笔记本测试。
    """What a generated ``.env`` should contain, given the environment.

    Carries only a data path someone actually chose. ``sitecustomize.py`` sets
    ML4T_DATA_PATH to ``<repo>/data`` when nothing else did, and marks it as a
    default; writing that into ``.env`` would promote the default to an explicit
    setting that step 2 of ``_resolve_data_path()`` returns — shadowing the
    populated test-data checkout and silently skipping every data-dependent
    notebook test on a clean clone.
    """
    lines = [f"ML4T_PATH={repo_root}\n"]
    data_path = environ.get("ML4T_DATA_PATH")
    if data_path and not environ.get("ML4T_DATA_PATH_IS_DEFAULT"):
        lines.append(f"ML4T_DATA_PATH={data_path}\n")
    return "".join(lines)


@pytest.fixture(scope="session", autouse=True)
def ci_env_setup():
    # 中文说明
    # 在 CI 中运行时创建 .env 文件（ML4T_DATA_PATH 由外部设置）。
    #
    # utils/config.py 要求 .env 文件存在。
    # 在 CI 中，环境变量由工作流设置，但仍需有 .env 文件，
    # 以免导入时发生 FileNotFoundError。
    """Create .env file if running in CI (where ML4T_DATA_PATH is set externally).

    utils/config.py requires a .env file to exist.
    In CI, environment variables are set by the workflow, but the .env
    file still needs to exist to avoid FileNotFoundError on import.
    """
    env_file = REPO_ROOT / ".env"
    created = False

    if not env_file.exists():
        env_file.write_text(generated_env_contents(REPO_ROOT, os.environ))
        created = True

    yield

    # 清理 CI 创建的 .env（不留下生成的文件）
    if created and env_file.exists():
        env_file.unlink()


def _holds_datasets(path: Path) -> bool:
    # 中文说明
    # 若数据目录在文档所述的两个深度之一包含 Parquet 文件，则返回 True。
    #
    # ``sitecustomize._has_datasets`` 采用相同的判断，原因也相同：
    # ``data/`` 下的 ``config.yaml`` 和 ``download.py`` 受 Git 跟踪，
    # 而该目录下的所有 Parquet 文件都被 Git 忽略。因此，即使目录存在且非空，
    # 也无法据此判断是否有数据可读。
    """True where a data directory holds parquet at either documented depth.

    The same test ``sitecustomize._has_datasets`` applies, and for the same
    reason: ``data/`` is tracked for its ``config.yaml`` and ``download.py``
    while every parquet under it is gitignored, so existing and being non-empty
    say nothing about whether there is data to read.
    """
    return any(next(path.glob(p), None) for p in ("*/*.parquet", "*/*/*.parquet"))


def _resolve_data_path() -> Path | None:
    # 中文说明
    # 从环境变量、.env 文件或默认位置查找 ML4T_DATA_PATH。
    #
    # pytest-xdist 工作进程可能不会继承父进程设置的环境变量，
    # 因此还要检查 .env 文件和 test-data 的约定位置。
    """Find ML4T_DATA_PATH from env var, .env file, or default location.

    pytest-xdist workers may not inherit env vars set by the parent process,
    so we also check the .env file and well-known test-data locations.
    """
    # 1. 显式设置的环境变量（适用于单进程 pytest 和 CI）。
    # 如果此前未设置该变量，sitecustomize.py 会将 ML4T_DATA_PATH 设为 <repo>/data，
    # 并将其标记为默认值。此处不能优先采用该默认值：受版本控制的 data/
    # 目录树总是非空，采用它就会遮蔽下方已包含数据的 test-data 检出目录，
    # 导致所有依赖数据的笔记本测试都被悄然跳过。
    # 第 4 步才会对该路径做实际检查，即查看其中是否有 Parquet 文件。
    env_path = os.environ.get("ML4T_DATA_PATH")
    if env_path and not os.environ.get("ML4T_DATA_PATH_IS_DEFAULT"):
        p = Path(env_path).expanduser().resolve()
        if p.exists() and any(p.iterdir()):
            return p

    # 2. 从 .env 文件读取（适用于 xdist 工作进程）。
    # 与第 1 步一样，这里也不能以目录非空作为判断条件：如果 .env 指向仓库自身的 data/，
    # 仅凭受版本控制的目录骨架就能通过检查，
    # 这会重新引入上面的标记和第 4 步的 glob 匹配
    # 所要防止的问题。CI 会显式写入这样一份 .env 文件，
    # 因此在 CI 中实际走的是这个分支。
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("ML4T_DATA_PATH") and "=" in line:
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val and not val.startswith("#"):
                    p = Path(val).expanduser().resolve()
                    if _holds_datasets(p):
                        return p

    # 3. test-data 仓库的约定位置
    test_data = Path.home() / "ml4t" / "test-data" / "data"
    if test_data.exists() and (test_data / "etfs").exists():
        return test_data

    # 4. 默认位置：仓库自身的 data/ 目录
    repo_data = REPO_ROOT / "data"
    if repo_data.exists() and any(repo_data.glob("*/*.parquet")):
        return repo_data

    return None


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory):
    # 中文说明
    # 返回测试使用的数据目录。
    #
    # 依次从环境变量、.env 文件、test-data 仓库的约定位置或本仓库的 data/ 目录
    # 解析 ML4T_DATA_PATH。支持 pytest-xdist。
    """Return the data directory for tests.

    Resolves ML4T_DATA_PATH from env var, .env file, well-known test-data
    repo location, or repo's data/ directory. Works with pytest-xdist.
    """
    resolved = _resolve_data_path()
    if resolved:
        os.environ["ML4T_DATA_PATH"] = str(resolved)
        return resolved

    # 找不到数据目录时，创建临时目录
    data_dir = tmp_path_factory.mktemp("ml4t_data")
    os.environ["ML4T_DATA_PATH"] = str(data_dir)
    return data_dir


@pytest.fixture(scope="session")
def populated_data_dir(test_data_dir):
    # 中文说明
    # 返回已填入测试数据的目录。
    #
    # 如果 ML4T_DATA_PATH 指向预先备好的数据（例如 GHA 从
    # ml4t/third-edition-test-data 检出的数据），则直接返回该目录。
    """Return a data directory populated with test data.

    If ML4T_DATA_PATH points to pre-populated data (e.g., from GHA checkout
    of ml4t/third-edition-test-data), returns it directly.
    """
    if (test_data_dir / "etfs" / "market" / "etf_universe.parquet").exists():
        return test_data_dir

    pytest.skip("No test data available. Set ML4T_DATA_PATH or run in CI.")


def _resolve_intermediates_root() -> Path | None:
    # 中文说明
    # 返回预先计算的流水线中间结果所在的位置，找不到时返回 ``None``。
    #
    # 依次检查两个候选位置，因为两个运行环境使用的路径不同：
    # 先检查与解析出的数据路径同级的目录（这是 test-data 仓库的布局，
    # CI 会将该仓库检出到工作区下），再检查工作站上的约定路径。
    # 如果工作站的 ``ML4T_DATA_PATH`` 指向标准的 Dropbox 数据根目录，
    # 其父目录中并无中间结果，只检查第一个位置就会漏掉这类工作站；
    # 只检查第二个位置则会漏掉所有 CI 运行器。下方预填数据的夹具一直会检查这两个位置，
    # 而 ``intermediates_dir`` 以前只检查第一个，因此使用它的测试
    # 在各处运行时都被跳过了。
    """Where the pre-computed pipeline intermediates are, or ``None``.

    Two candidates, in order, because the two places this runs disagree on both:
    beside the resolved data path (the test-data repo layout, which is what CI has -
    the checkout lands under the workspace), then the well-known workstation path.
    Taking only the first misses a workstation whose ``ML4T_DATA_PATH`` points at the
    canonical Dropbox data root, whose parent holds no intermediates; taking only the
    second misses every CI runner. The seeding fixture below has always tried both;
    ``intermediates_dir`` tried only the first, which is why the tests that consume it
    skipped everywhere.
    """
    data_path = _resolve_data_path()
    candidates = []
    if data_path:
        candidates.append(Path(data_path).parent / "intermediates")
    candidates.append(Path.home() / "ml4t" / "test-data" / "intermediates")
    for candidate in candidates:
        if candidate.exists() and any(candidate.iterdir()):
            return candidate
    return None


@pytest.fixture(scope="session")
def intermediates_dir(test_data_dir):
    # 中文说明
    # 返回存放预先计算的流水线中间结果的目录。
    #
    # 运行下游章节（第 11 章及以后）的笔记本时，需要流水线各阶段生成的标签和特征。
    # 这些数据已预先计算并保存在 test-data 仓库中。
    #
    # 这里请求 ``test_data_dir`` 是为了利用它的副作用：它将解析出的数据路径写入
    # ``ML4T_DATA_PATH``，供会话后续使用。它本身不会跳过测试
    # （执行跳过操作的是 ``populated_data_dir`` 夹具）。中间结果的路径
    # 由 ``_resolve_intermediates_root`` 提供，预填数据的夹具也使用该函数。
    """Return directory with pre-computed pipeline intermediates.

    When running downstream chapters (Ch11+), they need labels/features
    from pipeline stages. These are pre-computed and stored in test-data repo.

    ``test_data_dir`` is requested for its side effect - it puts the resolved data
    path in ``ML4T_DATA_PATH`` for the rest of the session - not for a skip, which it
    does not do (``populated_data_dir`` is the fixture that skips). The path itself
    comes from ``_resolve_intermediates_root``, which the seeding fixture uses too.
    """
    return _resolve_intermediates_root()


SEEDED_SUBDIRS = ("features", "labels", "evaluation", "run_log", "results", "benchmark")


def seed_case_study_intermediates(src: Path, dst: Path) -> None:
    # 中文说明
    # 使 ``dst`` 只包含夹具为单个案例研究提供的中间结果。
    #
    # 每次都替换，不能只填补缺项。CI 每次都会将夹具检出到干净的容器中；
    # 而以前在已有的 ``ML4T_OUTPUT_DIR`` 中重新运行测试任务时，会保留
    # 上次运行留下的全部内容。对 ``run_log/registry.db`` 而言，这包括上次登记的每次训练、
    # 每个预测集和每次回测。于是，笔记本会解析到夹具和生产环境中都没有的标识，
    # 导致相同代码在本地和 CI 中运行时，失败的测试项
    # 各不相同。
    #
    # 无论夹具是否仍提供对应的源目录，都要删除目标子目录。
    # 夹具已不再提供的子目录，恰恰是永远不会被新内容
    # 覆盖的残留项。
    #
    # ``src`` 还包含顶层文件（``etfs/eligibility.csv``、``protocol.yaml``、
    # ``baseline_checkpoint.yaml``），下游笔记本通过
    # ``get_case_study_dir()`` 读取它们，因此也要复制。
    """Make ``dst`` hold the fixture's intermediates for one case study, and only those.

    Replace, never fill a gap. CI checks the fixture out into a clean container every
    time; a lane re-running into an existing ``ML4T_OUTPUT_DIR`` used to keep whatever
    the previous run had left, which for ``run_log/registry.db`` means every training
    run, prediction set and backtest that run registered. The notebooks then resolved
    identities neither the fixture nor production carries, so the same code produced a
    different failure list locally than it did in CI.

    A destination subdir is removed whether or not the fixture still ships a source for
    it. One the fixture has stopped shipping is precisely the leftover nothing would
    ever overwrite.

    ``src`` also holds top-level files (``etfs/eligibility.csv``, ``protocol.yaml``,
    ``baseline_checkpoint.yaml``) that downstream notebooks read through
    ``get_case_study_dir()``, so they are copied too.
    """
    for subdir in SEEDED_SUBDIRS:
        src_sub = src / subdir
        dst_sub = dst / subdir
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        if src_sub.exists():
            shutil.copytree(src_sub, dst_sub)

    for item in src.iterdir():
        if item.is_file():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst / item.name)


GENERATED_CASE_DIRS = ("features", "labels", "run_log")


def _checkout_shaped_release_root(output_dir: Path) -> Path:
    # 中文说明
    # 构建与干净的仓库检出目录结构相同的发布目录树，供测试框架读取标准数据。
    #
    # `open_study` 相对于发布根目录定位标准数据，以前默认使用
    # `REPO_ROOT`。在维护者的工作树中，`case_studies/<cs>/run_log` 是指向
    # `~/ml4t/artifacts` 内部的符号链接，因此测试框架运行时会将本机已发布的目录记录
    # 叠加到隔离工作区上。对刚预填好的 fx_pairs 夹具实测，工作区只有 23 行，
    # 实际却读到了 749 行目录记录。CI 运行器没有这样的符号链接，
    # 只读到了预填的 23 行。相同代码在两个环境中读取的行不同，
    # 因此本地测试通过不能证明 CI 也会通过，本地失败也不能证明 CI 会失败。
    # 实际确实发生过这样的读取：一次回测选中了夹具中没有的两项已发布预测，
    # 登记了它们的标识，下一阶段便因工作区中缺少 `predictions.parquet` 而失败。
    #
    # 因此，测试框架为它提供专用的发布根目录，其中包含仓库检出时应有的内容，
    # 即 `config/` 和受版本控制的顶层文件。与检出目录一样，其中没有
    # `run_log`。通过发布根目录读取的内容仅限于此：目录查询读取
    # `<release case dir>/run_log`，`create_experiment` 读取 `config/`，笔记本加载的
    # 所有内容则经由 `get_case_study_dir()` 读取，该函数使用 ML4T_OUTPUT_DIR 指定的路径。
    #
    # 这里使用符号链接而不复制文件，因此每个会话都无需承担复制成本，
    # 内容也始终与源目录树一致。
    """A released tree shaped like a clean checkout, for the harness to read canonical from.

    `open_study` resolves its canonical reads against a release root, and the default was
    `REPO_ROOT`. In a maintainer worktree `case_studies/<cs>/run_log` there is a symlink
    into `~/ml4t/artifacts`, so a harness run overlaid the machine's published catalog
    onto its isolated workspace - measured on a freshly seeded fx_pairs fixture as 749
    catalog rows where the workspace held 23 - while a CI runner, which has no such
    symlink, read the seeded 23 and nothing else. The same code took different rows in
    the two places, so a local pass was not evidence of a CI pass and a local failure was
    not evidence of a CI failure. The reads that produced it are real: a backtest selected
    two published predictions the fixture did not have, registered their identities, and
    the next stage failed on a `predictions.parquet` the workspace has no copy of.

    So the harness gives it a release root of its own, carrying what a checkout carries -
    `config/` and the tracked top-level files - and, exactly like a checkout, no
    `run_log`. Nothing else is read through the release root: the catalogs read
    `<release case dir>/run_log`, `create_experiment` reads `config/`, and everything a
    notebook loads goes through `get_case_study_dir()`, which follows ML4T_OUTPUT_DIR.

    Symlinks rather than copies, so this costs nothing per session and cannot drift from
    the tree it mirrors.
    """
    release = output_dir / ".release"
    cases = release / "case_studies"
    cases.mkdir(parents=True, exist_ok=True)
    source_root = REPO_ROOT / "case_studies"
    shared = cases / "config"
    if not shared.exists() and (source_root / "config").is_dir():
        shared.symlink_to(source_root / "config", target_is_directory=True)
    for cs_id in CASE_STUDY_IDS:
        source = source_root / cs_id
        if not source.is_dir():
            continue
        target = cases / cs_id
        target.mkdir(exist_ok=True)
        for entry in source.iterdir():
            if entry.name in GENERATED_CASE_DIRS or entry.name.startswith("."):
                continue
            if entry.is_dir() and entry.name != "config":
                continue
            link = target / entry.name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(entry, target_is_directory=entry.is_dir())
    return release


@pytest.fixture(scope="session")
def seeded_output_dir(tmp_path_factory):
    # 中文说明
    # 会话级输出目录，预先放入案例研究配置文件。
    #
    # 章节笔记本会通过 get_case_study_dir() 读取案例研究的 setup.yaml。
    # 即使 ML4T_OUTPUT_DIR 将写入重定向到临时目录，这些配置也必须存在。
    # 此夹具将实际配置文件复制到测试输出目录，
    # 以便笔记本找到它们。
    #
    # 使用 pytest-xdist 时，每个工作进程使用单独的子目录，以免多个工作进程
    # 同时预填数据时在执行 shutil.rmtree/copytree 时发生竞态。
    #
    # 基础目录取自 :data:`_STARTING_OUTPUT_DIR`，而非当时的环境。
    # 此夹具的作用域是整个会话，在第一个需要它的测试运行时才执行，
    # 因此，以前在这里读取环境会采纳先前的测试或作用域更大的夹具留下的值。
    # 详见该常量旁的注释。
    """Session-scoped output dir seeded with case study config files.

    Chapter notebooks that read case study setup.yaml (via get_case_study_dir())
    need these configs to exist even when ML4T_OUTPUT_DIR redirects writes to
    a temp directory. This fixture copies the real config files into the test
    output dir so notebooks can find them.

    With pytest-xdist, each worker gets its own subdirectory to avoid races
    on shutil.rmtree/copytree when multiple workers seed simultaneously.

    The base comes from :data:`_STARTING_OUTPUT_DIR` rather than from the live environment.
    This fixture is session-scoped and runs at whatever point the first test needing it runs,
    so reading the environment here adopted whatever an earlier test or a higher-scoped
    fixture had left in it - see the note beside that constant.
    """
    base_dir = _STARTING_OUTPUT_DIR
    if base_dir:
        # 使用 xdist 时，在路径末尾追加工作进程 ID，以避免竞态
        worker_id = os.environ.get("PYTEST_XDIST_WORKER", "")
        if worker_id:
            output_dir = Path(base_dir) / f"worker_{worker_id}"
        else:
            output_dir = Path(base_dir)
    else:
        output_dir = tmp_path_factory.mktemp("ml4t_output")

    # 设置环境变量，使笔记本可以找到当前工作进程的输出目录
    global _SESSION_OUTPUT_DIR
    os.environ["ML4T_OUTPUT_DIR"] = str(output_dir)
    _SESSION_OUTPUT_DIR = str(output_dir)

    # 同时设置一个独立于 REPO_ROOT 的发布根目录，使在此打开的研究读取的标准数据行
    # 与 CI 运行器相同。参见 _checkout_shaped_release_root。
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ML4T_RELEASE_ROOT"] = str(_checkout_shaped_release_root(output_dir))

    cs_root = REPO_ROOT / "case_studies"

    # 复制各案例研究的配置文件（setup.yaml、训练选项列表、回测预设等）
    for cs_id in CASE_STUDY_IDS:
        src_config_dir = cs_root / cs_id / "config"
        if not src_config_dir.exists():
            continue
        dst_config_dir = output_dir / cs_id / "config"
        if dst_config_dir.exists():
            shutil.rmtree(dst_config_dir)
        shutil.copytree(src_config_dir, dst_config_dir)
        _trim_label_configs(dst_config_dir)

    # 复制全局模型预设（case_studies/config/），以便 load_configs() 找到它们。
    # load_configs() 按 {case_dir.parent}/config/{model_type}/*.yaml 查找预设。
    # 这里复制文件而不创建符号链接，以便修改预设来加快测试。
    global_config_src = cs_root / "config"
    global_config_dst = output_dir / "config"
    if global_config_src.exists():
        if global_config_dst.exists():
            shutil.rmtree(global_config_dst)
        shutil.copytree(global_config_src, global_config_dst)
        _patch_presets_for_testing(global_config_dst)

    # 从 test-data 仓库复制流水线中间结果（特征、标签、run_log）。
    # 这些结果已预先计算，因此下游笔记本（第 11 章及以后）无需先执行
    # 完整流水线即可运行。
    # 在与数据目录同级的位置（test-data 仓库的布局）或约定路径下查找中间结果。
    data_path = _resolve_data_path()
    intermediates_root = _resolve_intermediates_root()
    if intermediates_root and intermediates_root.exists():
        for cs_id in CASE_STUDY_IDS:
            src = intermediates_root / cs_id
            if not src.exists():
                continue
            dst = output_dir / cs_id
            seed_case_study_intermediates(src, dst)
            # 统一数据模式：test-data 中的预测 Parquet 文件采用旧的列名约定
            # （y_score / y_true /
            # fold_id），生产环境的注册表使用 (prediction / actual / fold)。
            # 在原文件中重命名列，使通过 get_case_study_dir() 读取数据的笔记本
            # 直接获得标准列名，无需为每个笔记本单独编写兼容代码。
            preds_root = dst / "run_log" / "predictions"
            if preds_root.exists():
                _migrate_predictions_schema(preds_root)

    # 复制案例研究以外的中间结果（章节级夹具）。
    # 这些中间结果供下游教学笔记本使用，但不属于各案例研究的流水线
    # （例如第 16 章的信号比较和第 20 章的综合分析）。
    if intermediates_root and intermediates_root.exists():
        for extra_id in ["ch16_signal_method_comparison", "ch20_synthesis"]:
            src = intermediates_root / extra_id
            if not src.exists():
                continue
            dst = output_dir / extra_id
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    # 预填最小的结果夹具，使下游笔记本（潜在因子、深度学习、
    # 回测）无需运行上游步骤即可找到基准结果。
    # 这些夹具用于补足已有中间结果的缺项（例如第 25 章的演示预测、
    # 第 15 章的因果分析 JSON 文件以及合成的注册表条目）。
    from tests.fixtures.seed_results import seed_results

    seed_results(output_dir, CASE_STUDY_IDS)

    # 这里有意不向预览根目录预填数据。`Study.activate()` 仅将 `labels` 和
    # `features` 链接到预览案例目录，并在那里打开一个空注册表。为了让只读的下游笔记本
    # 能找到候选项索引，看起来也可以向该根目录预填数据。
    # 但 etfs 上的实测表明，这样做得不偿失：预填的数据行与预览运行实际拟合得到的预测
    # 归入同一个 `(split, family, label)` 覆盖组，而预填数据在组内不可能胜出，
    # 因为预填产物仅涵盖 60 个日期，实际拟合的产物则涵盖 447-483 个日期。
    # 结果，`full_coverage_prediction_sql` 对两者都不予接纳，`14_backtest`
    # 也拒绝对任何候选项排名。预览根目录留空时，`13_model_analysis` 仍能通过，
    # 也不会出现拒绝排名的情况。
    #
    # 如果笔记本在预览模式下确实没有可读的数据，就应明确说明；
    # 14 至 18 中拒绝继续执行时就已如此处理。

    # 面向读者的加密货币工作流会将已预填数据的案例目录作为 Study 工作区打开。
    # 显式标记这个已有的夹具根目录，以免 Study.open 将其误认为无关目录，
    # 并使预览输出保存在当前测试工作进程的输出根目录下。
    crypto_root = output_dir / "crypto_perps_funding"
    (crypto_root / ".study.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "case_study": "crypto_perps_funding",
                "baseline_source_commit": "test-fixture",
                "baseline_manifest_sha256": "test-fixture",
                "fixture": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    # 为 AQR 因子数据创建符号链接，以便 AQRFactorProvider 在 ~/ml4t/data/aqr_factors 找到这些数据
    aqr_src = data_path.parent / "data" / "factors" / "aqr" if data_path else None
    if aqr_src is None:
        aqr_src = Path.home() / "ml4t" / "test-data" / "data" / "factors" / "aqr"
    aqr_dst = Path.home() / "ml4t" / "data" / "aqr_factors"
    if aqr_src.exists() and not aqr_dst.exists():
        aqr_dst.parent.mkdir(parents=True, exist_ok=True)
        aqr_dst.symlink_to(aqr_src)

    return output_dir


# 上面导入的 _patch_presets_for_testing 和 _trim_label_configs，以及前者读取的
# _TEST_PRESET_PATCHES 表，都定义在 tests/preset_patches.py 中。
# tests/generate_intermediates.py 也会导入它们；该脚本须能在未安装 pytest 时
# 独立运行，因此不能将这些定义放在本模块中。
# 直到 2026-07-30，这里都还有一份重复的 _trim_label_configs 实现；
# generate_intermediates.py 中的版本在错误的目录中匹配文件，结果什么也没裁剪。

_PREDICTION_COL_RENAMES = {
    "y_score": "prediction",
    "y_true": "actual",
    "fold_id": "fold",
}


def _migrate_predictions_schema(preds_root: Path) -> None:
    # 中文说明
    # 重命名 test-data 中的预测列，使其符合生产环境的标准数据模式。
    #
    # test-data 中的 Parquet 文件使用旧的列名约定生成
    # （y_score / y_true / fold_id）。生产环境的注册表使用
    # (prediction / actual / fold)。只需遍历一次预填的预测目录树，
    # 即可避免为每个笔记本单独编写兼容代码，同时保留 test-data 原样，
    # 使其仍可按自身仓库的节奏更新。
    """Rename test-data prediction columns to canonical production schema.

    Test-data parquets were generated with an older convention
    (y_score / y_true / fold_id). Production registry uses
    (prediction / actual / fold). Walking the seeded predictions tree once
    avoids per-notebook compat shims while keeping test-data immutable on
    its own repo schedule.
    """
    import polars as pl

    for parquet in preds_root.rglob("predictions.parquet"):
        cols = pl.read_parquet(parquet, n_rows=0).columns
        renames = {old: new for old, new in _PREDICTION_COL_RENAMES.items() if old in cols}
        if not renames:
            continue
        df = pl.read_parquet(parquet).rename(renames)
        df.write_parquet(parquet)


# ---------------------------------------------------------------------------
# GPU 标记：在收集测试时，根据覆盖配置添加 `@pytest.mark.gpu`。
# 用法：pytest -m gpu  （仅 GPU） | pytest -m "not gpu" （仅 CPU）
# ---------------------------------------------------------------------------


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: notebook requires GPU (from overrides.yaml gpu: true)")
    config.addinivalue_line(
        "markers",
        "long_running: notebook takes >10min even with reduced params (from overrides.yaml long_running: true)",
    )
    config.addinivalue_line(
        "markers",
        "weekly: notebook tier=weekly — runs only in scheduled weekly-external workflow. "
        "To execute locally, set ML4T_TEST_TIER=weekly alongside `pytest -m weekly`; "
        "without the env var, matching items are collected but skipped.",
    )
    config.addinivalue_line(
        "markers",
        "on_demand: notebook tier=on_demand — runs only on manual dispatch (e.g., GPU Tier 3). "
        "To execute locally, set ML4T_TEST_TIER=on_demand alongside `pytest -m on_demand`; "
        "without the env var, matching items are collected but skipped.",
    )
    config.addinivalue_line(
        "markers",
        "drift: live external drift smoke (Phase 3) — one tiny real pull per free "
        "data source. Network-bound; runs only in the scheduled weekly-external "
        "workflow's `drift` job, never per-PR.",
    )


def pytest_collection_modifyitems(items):
    # 中文说明
    # 根据 overrides.yaml 中的标志为测试项添加标记。
    """Add markers to test items based on overrides.yaml flags."""
    from tests.pm_helpers import (
        TIER_ON_DEMAND,
        TIER_WEEKLY,
        get_overrides,
        get_reruns,
        get_tier,
    )

    # pytest-rerunfailures 提供 @pytest.mark.flaky(reruns=N)。只检测一次，
    # 这样在第 2 步引入该依赖后，各笔记本的重跑配置就会自动生效。
    try:
        import pytest_rerunfailures  # noqa: F401

        has_rerunfailures = True
    except ImportError:
        has_rerunfailures = False

    for item in items:
        if hasattr(item, "callspec") and "notebook_path" in item.callspec.params:
            nb_path = item.callspec.params["notebook_path"]
            rel = (
                nb_path.relative_to(REPO_ROOT).with_suffix("")
                if hasattr(nb_path, "relative_to")
                else nb_path
            )
            overrides = get_overrides(str(rel)) or {}
            if overrides.get("gpu"):
                item.add_marker(pytest.mark.gpu)
            if overrides.get("long_running"):
                item.add_marker(pytest.mark.long_running)

            tier = get_tier(overrides)
            if tier == TIER_WEEKLY:
                item.add_marker(pytest.mark.weekly)
            elif tier == TIER_ON_DEMAND:
                item.add_marker(pytest.mark.on_demand)

            reruns = get_reruns(overrides)
            if reruns > 0 and has_rerunfailures:
                item.add_marker(pytest.mark.flaky(reruns=reruns, reruns_delay=30))


# ---------------------------------------------------------------------------
# 增量保存结果：每项测试结束后写入 JSONL，即使进程被终止，结果也能保留。
# 结果文件：/tmp/ml4t-test-results.jsonl
# ---------------------------------------------------------------------------

_RESULTS_PATH = Path(os.environ.get("ML4T_RESULTS_FILE", "/tmp/ml4t-test-results.jsonl"))
_test_start_times: dict[str, float] = {}


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # 中文说明
    # 记录测试开始时间。
    """Record test start time."""
    _test_start_times[item.nodeid] = time.time()


@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report):
    # 中文说明
    # 每项测试完成后，立即将其结果写入 JSONL。
    """Write each test result to JSONL as it completes."""
    if report.when != "call" and not (report.when == "setup" and report.skipped):
        return

    start = _test_start_times.pop(report.nodeid, 0)
    duration = report.duration if hasattr(report, "duration") else 0

    outcome = report.outcome  # "passed"、"failed" 或 "skipped"

    record = {
        "nodeid": report.nodeid,
        "outcome": outcome,
        "duration_s": round(duration, 2),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if outcome == "failed" and report.longreprtext:
        record["error"] = report.longreprtext[:500]

    with open(_RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


@pytest.fixture(autouse=True)
def _restore_output_root():
    # 中文说明
    # 还原测试可能重定向过的进程全局输出根目录。
    #
    # ``Study.open``/``Study.activate`` 会设置 ``ML4T_OUTPUT_DIR`` 和
    # ``workspace._ACTIVE_OUTPUT_ROOT``。如果测试结束后其中任一项仍指向该测试自己的
    # tmp_path，该工作进程后续所有测试中的 ``get_case_study_dir`` 都会将路径解析到那里。
    #
    # 应还原变量，而非删除它：``seeded_output_dir`` 的作用域是整个会话，只写入一次
    # 各工作进程的路径。如果在清理时删除变量，该工作进程在余下的运行期间都会失去这个值，
    # 后续所有通过 ``get_case_study_dir`` 解析路径的模块就会读取已提交到仓库的
    # ``case_studies/`` 目录树，而非已预填数据的输出目录。将这段逻辑统一放在这里，
    # 是因为之前分散在各模块的十三份实现已经出现过分歧。
    """Put back the process-global output root a test may have redirected.

    ``Study.open``/``Study.activate`` set ``ML4T_OUTPUT_DIR`` and
    ``workspace._ACTIVE_OUTPUT_ROOT``, and a test that leaves either pointing into its own
    tmp_path makes ``get_case_study_dir`` resolve there for every later test in the worker.

    Restored rather than deleted: ``seeded_output_dir`` is session-scoped and writes the
    per-worker path exactly once, so a teardown that removes the variable removes it for the
    rest of the worker, and every later module resolving through ``get_case_study_dir`` then
    reads the committed ``case_studies/`` tree instead of the seeded output dir. This lives here
    rather than in each module because thirteen copies of it drifted apart once already.
    """
    # 对于设置会话值的那个测试，`previous` 不为 None。会话级夹具先于函数级夹具初始化，
    # 因此这里读取变量时，`seeded_output_dir` 已经写入了它，
    # 该测试不可能执行下方的 pop 分支。
    # 2026-09-15 的实测移除了两个模块中遮蔽该夹具的同名实现，并保持本文件不变：
    # 不论在该测试首次清理后，还是在此后每次清理后，该值都得以保留。曾有跟踪记录显示
    # 该值被移除，但记录时目录树中还留有一个同名实现，执行 pop 的正是它。
    previous = os.environ.get("ML4T_OUTPUT_DIR")
    yield
    if previous is None:
        os.environ.pop("ML4T_OUTPUT_DIR", None)
    else:
        os.environ["ML4T_OUTPUT_DIR"] = previous
    # 从 sys.modules 中读取模块，避免主动导入。这里要重置的状态全部保存在该模块中，
    # 因此，从未导入它的测试也就没有留下需要重置的状态；如果在这里导入，
    # 本次运行中的每项测试都要承担导入开销。`case_studies.research` 会引入
    # `utils.config`，当 ML4T_DATA_PATH 指向不存在的目录时，后者会在导入时抛出
    # FileNotFoundError。`test-unit` 作业正处于这种环境：它不检出 test-data，
    # 而且第 21 章的步骤也不覆盖工作流级别的路径。如果自动使用的夹具执行导入，
    # 该步骤中的每项测试都会在清理时出错：70 项通过，70 个错误，
    # 尽管这些测试根本没有从磁盘读取任何内容。
    workspace = sys.modules.get("case_studies.research.workspace")
    if workspace is None:
        return
    workspace._ACTIVE_OUTPUT_ROOT = None
    workspace._clear_root_sensitive_caches()


@pytest.fixture
def clean_env():
    # 中文说明
    # 提供干净的环境，并在测试结束后恢复原有环境的夹具。
    """Fixture that provides a clean environment and restores it after."""
    saved_env = os.environ.copy()
    yield os.environ
    os.environ.clear()
    os.environ.update(saved_env)


@pytest.fixture
def tmp_repo(tmp_path):
    # 中文说明
    # 将代替 ``REPO_ROOT`` 的目录初始化为真正的仓库。
    #
    # 给笔记本打标记时，会存储标记所引用的 blob 对象。``source_py_blob`` 的作用是让后续
    # 命令取回该对象并比较代码单元；如果只记录哈希值却不存储对象，
    # 该哈希值指向的就是一个不存在的对象。存储对象需要仓库，因此测试用某个目录
    # 代替 ``REPO_ROOT`` 时，必须确保该目录是一个仓库。
    #
    # 各模块通过 ``pytestmark = pytest.mark.usefixtures("tmp_repo")`` 按需启用此夹具，无需在这里
    # 自动启用，以免套件中的其他测试为自己根本不会读取的仓库执行 ``git init``。
    """Make a stand-in ``REPO_ROOT`` a real repository.

    Stamping a notebook stores the blob it names - ``source_py_blob`` exists so that a later
    command can fetch that blob and compare code cells, and a hash recorded without storing the
    object names something that is not there. Storing it needs somewhere to store it, so a test
    that stands ``REPO_ROOT`` on a directory has to stand it on a repository.

    Opt in per module with ``pytestmark = pytest.mark.usefixtures("tmp_repo")`` rather than
    autouse here, so the rest of the suite does not pay for a ``git init`` it never reads.
    """
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    return tmp_path
