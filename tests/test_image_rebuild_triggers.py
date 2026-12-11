# 中文说明
# 凡是决定镜像安装哪些内容的文件，其变更也必须触发该镜像的重建。
#
# `test-unit-image` 是必需检查，在 `ml4t/ml4t:latest` 中运行仓库的测试。它的第一步 `.github/scripts/check_env_matches_lock.py` 会拒绝在与 `uv.lock` 不一致的环境中执行任何测试。这样做是合理的，因为作业在已偏离锁文件的镜像中通过，并不能说明被测提交是否通过测试。
#
# 在 2026-09-05 之前，锁文件变更时，没有任何机制会重建已发布的镜像。`.github/workflows/docker-publish.yml` 只在推送 `v3.*` 标签或手动触发时运行。因此，一旦更新锁文件，`ml4t/ml4t:latest` 就会过时，环境检查也会拒绝使用它。`main` 和所有尚未关闭的拉取请求上的检查都会失败，直到有人手动触发重建。环境检查履行了应有的职责。缺失的是触发机制：更新锁文件时无法触发重建，也就无法让镜像继续满足检查条件。
#
# 现在由 `changes` 作业负责触发构建。推送到 `main` 时，它根据各镜像的路径过滤器决定运行哪些构建。接下来容易过时的就是这份路径列表：如果 Dockerfile 开始读取新的依赖清单，而过滤器没有加入相应路径，同样的故障就会以一种无人留意的形式重现。
#
# 合并后重建只是其中一半，单做这一半解决不了问题。修改锁文件的拉取请求同样无法通过环境检查：已发布的镜像只能根据已经合并的锁文件构建，而锁文件要合并，又必须先通过依赖这次重建的检查。因此，只要上述输入发生变化，`test.yml` 就会根据被测提交构建候选镜像，`test-unit-image` 随即在候选镜像中运行测试，不再使用 `latest`。
#
# 合并前后两部分都读取同一份列表。本测试直接从 Dockerfile 推导出这份列表，无需照抄任何一个工作流的配置。凡是 Dockerfile 从构建上下文中复制、用来决定安装内容的文件，无论是锁文件还是依赖清单，其路径都必须与 Dockerfile 自身的路径一起列入该镜像的过滤器。这样，测试会在添加清单的那次修改中就报错，不必等到发布时才发现遗漏。
"""A file that decides what an image installs must also rebuild that image.

`test-unit-image` is required and runs the repository's tests inside
`ml4t/ml4t:latest`. Its first step, `.github/scripts/check_env_matches_lock.py`,
refuses to measure anything in an environment that does not match `uv.lock` -
correctly, because a green job in a drifted image is not evidence about the
commit under test.

Until 2026-09-05 nothing rebuilt the published images when the lock moved:
`.github/workflows/docker-publish.yml` ran on a `v3.*` tag or a manual dispatch
and on nothing else. A lock bump therefore staled `ml4t/ml4t:latest`, the guard
refused it, and `main` plus every open pull request went red until someone
dispatched a rebuild by hand. The gap was not in the guard, which did exactly
what it exists to do; it was that a lock bump could not trigger the rebuild that
would have kept the guard satisfiable.

The trigger is now a `changes` job whose per-image path filters decide which
builds run on a push to `main`. That list is the thing that goes stale next: a
Dockerfile that starts reading a new dependency manifest, with nothing added to
the filter, reintroduces the same outage in a form no one is looking for.

Rebuilding after merge is only half of it, and on its own it is the wrong half.
A pull request that changes the lock cannot pass the guard either: the published
image can only be built from a lock that has landed, and the lock cannot land
without the check that needs the rebuild. So `test.yml` builds a candidate image
from the commit under test whenever those same inputs move, and `test-unit-image`
measures in that instead of in `latest`.

Both halves read the same list, and this derives it from the Dockerfiles rather
than restating either workflow. Every path a Dockerfile copies out of the build
context to decide what gets installed - a lock or a dependency manifest - must
appear in that image's filter, along with the Dockerfile itself. It fails on the
edit that adds the manifest, not on the release that discovers it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).parent.parent
WORKFLOW = REPO_ROOT / ".github/workflows/docker-publish.yml"
TEST_WORKFLOW = REPO_ROOT / ".github/workflows/test.yml"

# `changes` 作业中的过滤器名称 -> 用于构建对应镜像的 Dockerfile。这些名称就是工作流自身的输出名，因此一旦作业输出改名，测试就会在这里失败，避免某个镜像悄无声息地失去路径过滤。
IMAGES = {
    "ml4t": Path("envs/ml4t/Dockerfile"),
    "py312": Path("envs/py312/Dockerfile"),
    "benchmark": Path("envs/benchmark/Dockerfile"),
}

# 具体来说，“决定安装哪些内容”的文件是锁文件或解析依赖时读取的清单。将 kernel.json 或测试脚本复制到镜像中，不会改变任何已安装的发行包。如果这类文件也触发重建，那么每次与依赖无关的修改都会引发一次多架构构建。
DEPENDENCY_SUFFIXES = (".lock", ".toml")


def _context_dependency_paths(dockerfile: Path) -> set[str]:
    # 中文说明
    # *dockerfile* 从构建上下文复制的锁文件和清单文件的路径，均相对于仓库根目录。
    #
    # `COPY --from=...` 从其他构建阶段或外部镜像获取文件，而非从仓库获取，因此这些源路径不属于仓库，提交也无法更改其内容。`COPY` 行中除末尾目标路径外，其余文件路径都属于构建上下文。
    """Repo-relative lock and manifest paths *dockerfile* copies from the build context.

    `COPY --from=...` pulls from another stage or an external image rather than
    from the repository, so those sources are not repo paths and cannot be
    changed by a commit. Everything else on a `COPY` line except the final
    destination is a context path.
    """
    found: set[str] = set()
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\s*COPY\b", line):
            continue
        parts = line.split()[1:]
        if any(p.startswith("--from=") for p in parts):
            continue
        sources = [p for p in parts if not p.startswith("--")][:-1]
        found.update(s for s in sources if s.endswith(DEPENDENCY_SUFFIXES))
    return found


def _filters(workflow_path: Path = WORKFLOW) -> dict[str, list[str]]:
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    step = next(
        s
        for s in workflow["jobs"]["changes"]["steps"]
        if str(s.get("uses", "")).startswith("dorny/paths-filter")
    )
    return {name: list(paths) for name, paths in yaml.safe_load(step["with"]["filters"]).items()}


@pytest.mark.parametrize("image", sorted(IMAGES))
def test_every_dependency_input_rebuilds_its_image(image: str):
    # 中文说明
    # 过滤器涵盖构建实际读取的每个锁文件和清单文件。
    """The filter covers every lock and manifest the build actually reads."""
    dockerfile = IMAGES[image]
    filters = _filters()

    assert image in filters, f"docker-publish.yml has no `{image}` path filter"
    declared = set(filters[image])
    required = _context_dependency_paths(REPO_ROOT / dockerfile) | {dockerfile.as_posix()}
    missing = sorted(required - declared)

    assert not missing, (
        f"{dockerfile} reads {missing} to decide what it installs, but a change to "
        f"{'them' if len(missing) > 1 else 'it'} does not rebuild `{image}`. Add "
        f"{'them' if len(missing) > 1 else 'it'} to the `{image}` filter in "
        "docker-publish.yml, or the image drifts from the lock and `test-unit-image` "
        "goes red on main with no way to fix it but a manual dispatch."
    )


def test_a_push_to_main_can_trigger_a_build():
    # 中文说明
    # 故障发生时缺少的触发条件。
    #
    # 如果 `on` 中没有分支推送事件，更新锁文件就根本不会触发这个工作流，上述各镜像的过滤器也就无从筛选。
    """The trigger the outage was missing.

    Without a branch push in `on`, no lock bump reaches this workflow at all and
    the per-image filters above have nothing to filter.
    """
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML 会将未加引号的键 `on` 解析为布尔值 True。
    triggers = workflow.get("on") or workflow[True]

    assert "main" in (triggers["push"].get("branches") or []), (
        "docker-publish.yml does not run on a push to main, so nothing rebuilds the "
        "published images when uv.lock moves"
    )


def test_the_tag_trigger_is_not_path_filtered():
    # 中文说明
    # 无论对应提交修改了什么，发布标签都必须触发构建。
    #
    # `push` 下的 `paths:` 对标签和分支两种触发方式都生效。因此，如果在这里过滤，只要打标签的提交恰好没有修改锁文件，`v3.x` 就不会构建任何镜像。过滤应当放在 `changes` 作业中，构建作业只在推送分支时才查看它的结果。
    """A release tag must build regardless of what its commit touched.

    A `paths:` under `push` applies to the tag trigger as well as the branch one,
    so filtering there would make `v3.x` build nothing whenever the tagged commit
    happened not to touch a lock. The filtering belongs in the `changes` job,
    which the build jobs consult only for a branch push.
    """
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow.get("on") or workflow[True]

    assert "paths" not in triggers["push"], (
        "a `paths:` filter under `push` also filters the `v3.*` tag trigger - "
        "put the filtering in the `changes` job instead"
    )

    for job, spec in workflow["jobs"].items():
        if not job.startswith("build-"):
            continue
        assert "github.ref_type == 'tag'" in str(spec.get("if", "")), (
            f"{job} does not exempt a tag push from the `changes` filter, so a "
            "release tag would build nothing"
        )


def test_a_lock_change_measures_test_unit_image_in_a_candidate():
    # 中文说明
    # 这是合并前的那一半，也是锁文件更新之所以能够合并的原因。
    #
    # `test-unit-image` 是必需检查，它拒绝在与 `uv.lock` 不一致的镜像中运行测试。合并后再重建，无助于修改锁文件的拉取请求：已发布的镜像只能根据已经合并的锁文件构建，而锁文件要合并，又必须先通过依赖这次重建的检查。因此，凡是会使 `ml4t/ml4t:latest` 过时的输入变更，也必须让这个工作流根据被测提交构建候选镜像。
    """The pre-merge half, and the reason a lock bump is mergeable at all.

    `test-unit-image` is required and refuses to measure in an image that does not
    match `uv.lock`. Rebuilding after merge does not help a pull request that
    changes the lock: the published image can only be built from a lock that has
    landed, and the lock cannot land without the check that needs the rebuild. So
    the same inputs that stale `ml4t/ml4t:latest` must also make this workflow
    build a candidate from the commit under test.
    """
    required = _context_dependency_paths(REPO_ROOT / IMAGES["ml4t"]) | {IMAGES["ml4t"].as_posix()}
    declared = set(_filters(TEST_WORKFLOW).get("image-inputs", []))
    missing = sorted(required - declared)

    assert not missing, (
        f"a change to {missing} moves what the image installs, but test.yml would still "
        "measure test-unit-image in the published `latest`. Add "
        f"{'them' if len(missing) > 1 else 'it'} to the `image-inputs` filter, or that "
        "pull request cannot pass a required check and cannot merge."
    )


def test_the_candidate_build_never_publishes():
    # 中文说明
    # 拉取请求构建的镜像绝不能改变已发布标签的指向。
    #
    # 候选镜像仅供测试，不用于发布。任何人都能发起拉取请求，如果构建步骤会推送镜像，发起人就能替换仓库中所有其他作业信任的镜像。
    """A pull request's image must not be able to move a published tag.

    The candidate exists to be measured, not to ship: anyone can open a pull
    request, and a build step that pushed would let one replace the image every
    other job in the repository trusts.
    """
    workflow = yaml.safe_load(TEST_WORKFLOW.read_text(encoding="utf-8"))
    build = workflow["jobs"]["build-image-candidate"]

    for step in build["steps"]:
        with_ = step.get("with") or {}
        assert not with_.get("push"), f"{step.get('name')} pushes the candidate image"
        assert "push=true" not in str(with_.get("outputs", "")), (
            f"{step.get('name')} pushes the candidate image by digest"
        )
        assert not str(step.get("uses", "")).startswith("docker/login-action"), (
            "the candidate build authenticates to a registry, so it can publish"
        )


def test_a_broken_candidate_fails_the_required_check():
    # 中文说明
    # 这种失效方式会让整套检查形同虚设。
    #
    # 跳过的作业会被视为已满足必需检查。因此，在作业自身的 `if` 条件中排除候选镜像构建失败的情况，看似是实现“不回退到 `latest`”的直接写法，却恰好会在镜像无法构建时跳过 `test-unit-image`。这样，即使锁文件更新后镜像无法构建，镜像测试一次也没运行，该更新仍可合并。
    #
    # 因此，该作业无条件运行，并由其中一个步骤在候选镜像构建失败时将检查标记为失败。`build-image-candidate` 本身不属于必需检查，因此，只有这个步骤能防止构建已失败的拉取请求仍显示检查全部通过。
    """The failure mode that would make the whole thing decorative.

    A skipped job counts as a satisfied required check. So excluding a failed
    candidate in the job's own `if` - the obvious way to write "do not fall back
    to `latest`" - would skip `test-unit-image` exactly when the image could not
    be built, and a lock bump whose image is broken would become mergeable with
    the image tests never having run.

    The job therefore runs unconditionally and a step turns a broken candidate
    into a red check. `build-image-candidate` itself is not in the required set,
    so this step is the only thing standing between a failed build and a green
    pull request.
    """
    workflow = yaml.safe_load(TEST_WORKFLOW.read_text(encoding="utf-8"))
    job = workflow["jobs"]["test-unit-image"]

    assert str(job["if"]).strip() == "always()", (
        "test-unit-image must run unconditionally: any other condition can skip it, "
        "and a skipped required check is reported as satisfied"
    )

    guard = next(
        (
            step
            for step in job["steps"]
            if "needs.build-image-candidate.result == 'failure'" in str(step.get("if", ""))
        ),
        None,
    )
    assert guard is not None, (
        "nothing fails test-unit-image when the candidate build fails, so a lock bump "
        "whose image does not build would pass the check that exists to measure it"
    )
    assert "cancelled" in str(guard["if"]), (
        "the guard ignores a cancelled candidate build, which leaves the same hole"
    )
    assert "exit 1" in str(guard.get("run", "")), f"{guard.get('name')} does not fail the job"


# 这些作业在 ml4t 镜像中运行，因此必须检查镜像是否与锁文件一致。这里显式列出作业名称，因为自动识别依赖两种特定结构：作业级的 `container:`，或先解析镜像引用再执行 `docker run` 的步骤。如果重构让作业脱离这两种形式，单靠自动识别得到的集合就可能变为空集，下面的测试也就没有任何实际检查对象。此前，这个测试正是这样失去了对三个笔记本作业的覆盖。
JOBS_THAT_RUN_IN_THE_ML4T_IMAGE = frozenset(
    {"test-unit-image", "test-chapters", "test-case-studies", "test-neo4j"}
)


def _jobs_in_the_published_ml4t_image() -> dict[str, dict]:
    # 中文说明
    # 在 `ml4t/ml4t` 中运行的作业，以作业名称为键。
    #
    # 有两种形式符合条件。作业级的 `container:` 会在任何步骤运行之前指定使用已发布的镜像。步骤级的 `docker run` 则使用 `resolve-ml4t-image` 操作生成的引用，运行已发布的镜像或根据本次提交构建的候选镜像。这样，锁文件更新就能在它所声明的环境中接受测试。
    #
    # 这里只考虑 ml4t 镜像。`ml4t-py312` 和 `ml4t-benchmark` 在根目录锁文件所导出的约束下安装各自的依赖集，因此其已安装的发行包与该锁文件不同是正常的，下面的环境检查对它们不适用。
    """Jobs that execute in `ml4t/ml4t`, keyed by job name.

    Two shapes count. A job-level `container:` pins the published image before any
    step runs. A step-level `docker run` against the reference the
    `resolve-ml4t-image` action produces runs either the published image or a
    candidate built from this commit, which is what lets a lock bump be measured in
    the environment it declares.

    Only the ml4t image. `ml4t-py312` and `ml4t-benchmark` install their own
    dependency sets on top of a constraint derived from the root lock, so their
    installed distributions legitimately differ from it and the guard below does not
    apply.
    """
    workflow = yaml.safe_load(TEST_WORKFLOW.read_text(encoding="utf-8"))
    out = {}
    for name, spec in workflow["jobs"].items():
        container = spec.get("container")
        image = container.get("image") if isinstance(container, dict) else container
        steps = spec.get("steps") or []
        # 步骤级镜像解析有两种形式：使用共享的组合操作，或使用 test-unit-image 中内联的解析逻辑。两者最终都对 `steps.image.outputs.ref` 指定的镜像执行 `docker run`，实际使用的镜像由这个引用确定。
        resolves = any(
            "resolve-ml4t-image" in str(step.get("uses", ""))
            or "steps.image.outputs.ref" in str(step.get("run", ""))
            for step in steps
        )
        if image == "ml4t/ml4t:latest" or resolves:
            out[name] = spec
    return out


def test_the_guarded_set_is_the_set_that_runs_in_the_image():
    # 中文说明
    # 下面两个测试都对自动识别出的集合作断言，因此空集什么也证明不了。
    #
    # 两个测试都会筛选该集合，并断言没有筛出任何作业。如果识别规则再也匹配不到作业，就像这些作业从 `container:` 改用 `docker run` 时那样，集合就会变空，两个测试都会通过，原本要覆盖的内容却已漏检，而且没有任何地方报错。明确指定预期的集合成员，就能让测试在这种情况下报错，避免问题悄无声息地溜过。
    """The two tests below assert over a discovered set, so an empty one proves nothing.

    Both filter that set and assert the filter caught nothing. If the discovery stops
    matching - as it did when these jobs moved from `container:` to `docker run` - the
    set empties, both tests pass, and the coverage they exist for is gone with no
    failure anywhere. Pinning the expected membership is what makes that a red test
    rather than a silent one.
    """
    assert set(_jobs_in_the_published_ml4t_image()) == JOBS_THAT_RUN_IN_THE_ML4T_IMAGE


def test_every_job_in_the_published_image_checks_it_against_the_lock():
    # 中文说明
    # 每个在 ml4t 镜像中运行的作业都会检查该镜像是否与锁文件一致。
    #
    # 这些作业在步骤中选择镜像，因此，修改锁文件的提交会在根据该提交构建的镜像中接受测试。环境检查负责发现剩下的一种情况：镜像与锁文件的声明不符，无论是因为候选镜像没有构建，还是因为已发布的镜像已经偏离锁文件。
    #
    # 缺少这项检查时，环境偏差会表现为数值计算错误。在将 ml4t-diagnostic 更新到 0.1.4 的那次提交中，`cs-cme_futures` 出现了十三个交叉验证折的顺序错误，`ch26` 的检查也失败了，但这些错误都没有指出环境问题。上次镜像偏离锁文件时也出现了同样的症状，导致针对一个笔记本反复排查了四轮。
    #
    # 当时 `test-unit-image` 已改用候选镜像，而这三个作业尚未改用，缺少的正是这项检查。
    """Every job that runs in the ml4t image checks that image against the lock.

    These jobs choose their image at the step, so a commit that moves the lock is
    measured in an image built from that commit. The guard is what catches the case
    that remains: an image that is not what the lock declares, whether because the
    candidate was not built or because the published image has drifted.

    Without it the drift arrives as arithmetic. On the commit that moved
    ml4t-diagnostic to 0.1.4 it surfaced as thirteen fold-ordering errors inside
    `cs-cme_futures` and a red `ch26`, none of which names the environment - the same
    shape that cost four rounds of investigation aimed at a notebook the last time an
    image drifted off the lock.

    This is the check that was missing when `test-unit-image` was pointed at a
    candidate and these three jobs were not.
    """
    unguarded = sorted(
        name
        for name, spec in _jobs_in_the_published_ml4t_image().items()
        if not any(
            "check_env_matches_lock.py" in str(step.get("run", "")) for step in spec["steps"]
        )
    )

    assert not unguarded, (
        f"{unguarded} execute inside ml4t/ml4t:latest without first checking it against "
        "uv.lock, so a lock bump reaches them as a numerical failure in a notebook "
        "rather than as a statement about the environment"
    )


def test_the_guard_runs_before_anything_it_would_explain():
    # 中文说明
    # 如果在测试完成后才检查其运行前提，就只能解释已经发生的失败。
    """A guard after the work it qualifies explains a failure that already happened."""
    for name, spec in _jobs_in_the_published_ml4t_image().items():
        steps = [str(step.get("run", "")) for step in spec["steps"]]
        guard = next(i for i, s in enumerate(steps) if "check_env_matches_lock.py" in s)
        work = [i for i, step in enumerate(spec["steps"]) if "pytest" in str(step.get("run", ""))]

        assert not work or guard < min(work), (
            f"{name} runs its tests before checking the image against the lock"
        )
