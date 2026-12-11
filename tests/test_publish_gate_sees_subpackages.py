# 中文说明
# 发布门禁采用文档中供读者验证安装的检查命令，覆盖每个 ml4t 子包。
#
# `docker-publish.yml` 中的 `smoke-ml4t` 作业是镜像进入 Docker Hub 前运行的最后一个作业。
# 在 2026-09-08 之前，它只运行 `envs/test_all_imports.py --scan`，
# 无法发现子包故障。`envs/scan_imports.py` 只保留每个导入项的顶层名称，
# 因此 `from ml4t.live.brokers.ib import IBBroker` 到了检查环节就成了 `ml4t`，
# 而导入 `ml4t` 根本不会执行 `ml4t/live/__init__.py`。
#
# 这个问题确实发生过。在 2026-09-04 发布的镜像中，
# `import ml4t.live` 会引发 `RuntimeError: There is no current event loop in
# thread 'MainThread'`。第 25 章的每个笔记本都在执行第一个单元格前失败，
# 而 `docker compose run --rm ml4t python scripts/verify_installation.py` 这条
# `docs/installation.md` 中唯一用于判定安装通过或失败的命令，即使安装正确也以退出码 1 结束。
# 每次发布时，`smoke-ml4t` 在两种架构上都显示通过。将该缺陷重新引入已发布的镜像后实测发现，
# 扫描步骤的退出码为 0，`verify_installation.py`
# 的退出码为 1，并指出了 `ml4t-live`。
#
# 修复方法是将文档中供读者验证安装的检查用作发布门禁。要让门禁持续发挥作用，
# 必须始终满足以下两个条件，而两者都不会自动得到保证：
#
# 1. 门禁和文档中的检查必须使用同一条命令。如果只靠约定维持一致，两者就会悄然偏离，
#    而这种偏离很难察觉：两条命令仍能各自运行，
#    只是门禁检查的内容已不再对应读者执行的检查。
# 2. 门禁必须列出仓库实际导入的每个 `ml4t.<sub>`。编写此测试时，检查清单里就已经缺少 `ml4t.models`，
#    因此门禁还没在发布作业中运行过，
#    就已经漏掉了六个子包中的一个。
"""The publish gate is the documented reader check, and it sees every ml4t subpackage.

`docker-publish.yml`'s `smoke-ml4t` job is the last thing that runs before an image
reaches Docker Hub. Until 2026-09-08 it ran only `envs/test_all_imports.py --scan`,
which cannot see a broken subpackage: `envs/scan_imports.py` reduces every import to
its top-level name, so `from ml4t.live.brokers.ib import IBBroker` arrives as `ml4t`,
and importing `ml4t` never executes `ml4t/live/__init__.py`.

That is not hypothetical. The image published on 2026-09-04 carried an
`import ml4t.live` that raised `RuntimeError: There is no current event loop in
thread 'MainThread'`; every Chapter 25 notebook failed before its first cell, and
`docker compose run --rm ml4t python scripts/verify_installation.py` - the one
PASS/FAIL command `docs/installation.md` names - exited 1 on a correct install.
`smoke-ml4t` was green on both arches on every publish. Measured by reinstalling the
defect into the published image: the scan step exits 0, `verify_installation.py`
exits 1 and names `ml4t-live`.

The fix was to run the documented reader check as the publish gate. Two things have
to stay true for that to keep meaning anything, and neither is self-enforcing:

1. The gate and the documented check are the same command. Left as a convention it
   drifts, and the drift is invisible - both halves keep working, they just stop
   being about each other.
2. The gate names every `ml4t.<sub>` the repository imports. `ml4t.models` was
   already missing when this was written, so the gate was blind to one of the six
   before it ever ran in the publish job.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALL_DOC = REPO_ROOT / "docs" / "installation.md"
PUBLISH_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_installation.py"

_SKIP_DIRS = {".venv", ".git", "node_modules", "__pycache__", ".ipynb_checkpoints", "build"}


def _imported_ml4t_subpackages() -> set[str]:
    # 中文说明
    # 通过抽象语法树找出仓库中的 Python 代码实际导入的每个 ``ml4t.<sub>``。
    #
    # 用 grep 搜索还会收集到只在说明文字中出现的包名。例如，`24_autonomous_agents`
    # 在注释中提到了未来的 `ml4t.agent`，这样一来，门禁就得检查
    # 一个没有任何代码导入的包。
    """Every ``ml4t.<sub>`` the repository's Python actually imports, by AST.

    A grep would also collect the ones that appear in prose - `24_autonomous_agents`
    names a future `ml4t.agent` in a comment - and the gate would then be asked to
    check a package nothing imports.
    """
    found: set[str] = set()
    for path in REPO_ROOT.rglob("*.py"):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                parts = name.split(".")
                if parts[0] == "ml4t" and len(parts) >= 2:
                    found.add(f"ml4t.{parts[1]}")
    return found


def _gate_checked_subpackages() -> set[str]:
    # 中文说明
    # 记录 ``check_ml4t_libraries()`` 要求检查哪些包，但不实际导入它们。
    #
    # 直接调用函数本身，可以避免因另行复述函数的检查内容而导致测试过时。
    # 如果真的导入这些包，单元测试就必须在安装了整个 ml4t 软件栈的环境中
    # 才能运行。
    """What ``check_ml4t_libraries()`` asks for, recorded rather than imported.

    Driving the real function is what keeps this from going stale against a
    restatement of its contents; importing the packages for real would make a unit
    test depend on the whole ml4t stack being installed.
    """
    spec = importlib.util.spec_from_file_location("_verify_installation", VERIFY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    asked: list[str] = []
    module.check_import = lambda category, import_name, label=None: asked.append(import_name)
    module.check_from_import = lambda *a, **k: None
    module.check_ml4t_libraries()

    return {name for name in asked if name.startswith("ml4t.")}


def _documented_docker_gate() -> str:
    # 中文说明
    # `docs/installation.md` 指示使用 Docker 的读者运行的安装验证脚本。
    """The script `docs/installation.md` tells a Docker reader to run to verify."""
    section = re.search(
        r"^## Verify Your Installation\s*$(.*?)^## ", INSTALL_DOC.read_text(), re.M | re.S
    )
    assert section, "docs/installation.md no longer has a 'Verify Your Installation' section"

    commands = re.findall(
        r"docker compose run [^\n]*?\bml4t\b[^\n]*?\bpython\s+(\S+\.py)", section.group(1)
    )
    assert commands, (
        f"that section names no `docker compose run ... python <script>`:\n{section.group(1)}"
    )
    return commands[0]


def _jobs_publication_waits_for(workflow: dict, publishing_job: str = "merge-ml4t") -> set[str]:
    # 中文说明
    # ``publishing_job`` 运行前必须成功完成的所有作业，包括直接和间接依赖。
    #
    # 执行 `merge-ml4t` 时，`:latest` 和版本标签才开始指向新的构建产物。
    # 如果一项检查不在该作业的上游，那么无论失败信号多么醒目，
    # 都无法阻止有问题的镜像到达读者手中。
    """Every job that has to succeed before ``publishing_job`` runs, transitively.

    `merge-ml4t` is where `:latest` and the version tag start pointing at the new
    build. A check that is not upstream of it cannot stop a bad image reaching
    readers, however loudly it fails.
    """
    jobs = workflow["jobs"]
    upstream: set[str] = set()
    frontier = [publishing_job]
    while frontier:
        name = frontier.pop()
        needs = jobs.get(name, {}).get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        for dependency in needs:
            if dependency not in upstream:
                upstream.add(dependency)
                frontier.append(dependency)
    return upstream


def _scripts_run_by(workflow: dict, job_names: set[str]) -> set[str]:
    # 中文说明
    # 这些作业在容器内运行的每条 ``python <script>.py`` 命令。
    """Every ``python <script>.py`` those jobs run inside a container."""
    scripts: set[str] = set()
    for name in job_names:
        for step in workflow["jobs"].get(name, {}).get("steps", []):
            scripts.update(re.findall(r"\bpython\s+(/app/\S+\.py)", step.get("run", "")))
    return scripts


def test_the_documented_reader_check_gates_publication():
    # 中文说明
    # 门禁必须在标签改指新镜像之前运行，不能等到之后。
    #
    # 验证已发布的镜像只能事后发现问题：等到检查报错时，读者已经可以
    # 拉取有缺陷的镜像。`smoke-ml4t` 依赖 `merge-ml4t`，因此必须把检查
    # 放在 `merge-ml4t` 需要等待的作业中。
    """The gate has to run before the tags move, not after.

    Verifying a published image is a detector: it goes red once readers can
    already pull the break. `smoke-ml4t` needs `merge-ml4t`, so the check has to
    live somewhere `merge-ml4t` waits for instead.
    """
    workflow = yaml.safe_load(PUBLISH_WORKFLOW.read_text())
    documented = _documented_docker_gate()

    # 文档使用相对于仓库根目录的路径指定脚本，工作流将该根目录
    # 挂载到 /app。
    expected = f"/app/{documented.lstrip('./')}"

    before_publish = _jobs_publication_waits_for(workflow)
    gating = _scripts_run_by(workflow, before_publish)

    assert expected in gating, (
        f"docs/installation.md tells a Docker reader to run {documented!r} to verify the "
        f"install, but no job merge-ml4t waits for runs it - only {sorted(gating)}. Running "
        "it after merge-ml4t publishes `:latest` reports a broken image to a reader who can "
        "already pull it."
    )


def test_gate_checks_every_ml4t_subpackage_the_repo_imports():
    imported = _imported_ml4t_subpackages()
    checked = _gate_checked_subpackages()

    assert imported, "the AST scan found no ml4t.* imports at all, which cannot be right"

    missing = sorted(imported - checked)
    assert not missing, (
        f"{VERIFY_SCRIPT.name} does not check {missing}, which the repository imports. "
        "Nothing else looks at this granularity - the publish smoke test scans top-level "
        "names - so a break in one of these reaches Docker Hub green."
    )


def test_gate_does_not_ask_for_subpackages_nothing_imports():
    # 中文说明
    # 从反方向核对，确保清单列出的都是实际导入的子包，而非期望导入的子包。
    """The other direction, so the list stays a description rather than a wish."""
    imported = _imported_ml4t_subpackages()
    checked = _gate_checked_subpackages()

    stale = sorted(checked - imported)
    assert not stale, (
        f"{VERIFY_SCRIPT.name} checks {stale}, which nothing in the repository imports. "
        "Either an import was removed and the gate was not, or the name is wrong."
    )
