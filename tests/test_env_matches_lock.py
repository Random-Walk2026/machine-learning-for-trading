# 中文说明
# 这个检测器本可发现镜像过期长达 11 天的问题。
#
# `.github/scripts/check_env_matches_lock.py` 在 `ml4t/ml4t:latest` 内运行，将其中已安装的发行包与 `uv.lock` 逐一比对。本文件使用合成的包清单来检验比对逻辑，因为检查本身只能报告其所在环境的情况，而如果只见过检查通过，就无从确认检测器能否在有问题时报告失败。
#
# 这个检测器针对的是这样的情况：2026-07-16 构建的镜像包含 `ml4t-models==0.1.0a4`，而仓库从 2026-07-21 起声明的版本要求是 `>=0.1.0a6`。结果，公共 CI 连续十一天使用仓库未声明的一组依赖进行测试，在该环境下运行失败的笔记本看起来却像是出了数值计算问题。
"""The detector that would have caught the 11-day stale image.

`.github/scripts/check_env_matches_lock.py` runs inside `ml4t/ml4t:latest` and
compares its installed distributions against `uv.lock`. This file exercises the
comparison against synthetic inventories, because the check itself can only ever
report on the environment it happens to run in - and a detector that is only
observed passing is not known to be able to fail.

The condition it exists for: the image built 2026-07-16 carried
`ml4t-models==0.1.0a4` while the repository declared `>=0.1.0a6` from 2026-07-21,
so for eleven days public CI measured a dependency set the repository did not
declare, and the notebook that failed on it read as a numerical problem.
"""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "check_env_matches_lock", REPO_ROOT / ".github" / "scripts" / "check_env_matches_lock.py"
)
assert _spec and _spec.loader
check = importlib.util.module_from_spec(_spec)
sys.modules["check_env_matches_lock"] = check
_spec.loader.exec_module(check)


# --- 名称规范化 ------------------------------------------------------


def test_names_compare_under_pep503_normalization() -> None:
    # 中文说明
    # `ml4t_diagnostic`、`ML4T-Diagnostic` 和 `ml4t.diagnostic` 指的是同一个发行包。
    """`ml4t_diagnostic`, `ML4T-Diagnostic` and `ml4t.diagnostic` are one distribution."""
    assert (
        check.canonical("ML4T_Diagnostic")
        == check.canonical("ml4t.diagnostic")
        == "ml4t-diagnostic"
    )


def test_normalization_makes_a_differently_spelled_name_comparable() -> None:
    locked = {check.canonical("ML4T_Models"): "0.1.2"}
    installed = {check.canonical("ml4t-models"): "0.1.0a4"}
    assert check.drift(locked, installed) == [("ml4t-models", "0.1.2", "0.1.0a4")]


# --- 哪些情况算作版本漂移 ----------------------------------------------------


def test_an_environment_that_matches_the_lock_reports_nothing() -> None:
    locked = {"polars": "1.20.0", "numpy": "2.3.1"}
    assert check.drift(locked, dict(locked)) == []


def test_a_version_below_the_locked_one_is_drift() -> None:
    # 中文说明
    # 这里重现了已报告的问题：镜像中的包比锁定版本落后一个发行版。
    """The filed instance, restated: the image lagged the lock by one release."""
    locked = {"ml4t-models": "0.1.0a6"}
    installed = {"ml4t-models": "0.1.0a4"}
    assert check.drift(locked, installed) == [("ml4t-models", "0.1.0a6", "0.1.0a4")]


def test_a_version_above_the_locked_one_is_drift_too() -> None:
    # 中文说明
    # 由于版本约束允许浮动，LightGBM 的版本发生了 4.6.0 -> 4.7.0 的变化，导致构建失败。
    """LightGBM went 4.6.0 -> 4.7.0 under a floating pin and broke the build."""
    locked = {"lightgbm": "4.6.0"}
    installed = {"lightgbm": "4.7.0"}
    assert check.drift(locked, installed) == [("lightgbm", "4.6.0", "4.7.0")]


def test_a_distribution_the_lock_does_not_pin_is_not_drift() -> None:
    assert check.drift({"polars": "1.20.0"}, {"polars": "1.20.0", "ipdb": "0.13.13"}) == []


def test_a_locked_distribution_the_environment_omits_is_not_drift() -> None:
    # 中文说明
    # 锁文件还为特定镜像无须包含的可选依赖和平台解析依赖版本。
    """The lock resolves extras and platforms an image is not meant to carry."""
    assert check.drift({"polars": "1.20.0", "darts": "0.38.0"}, {"polars": "1.20.0"}) == []


# --- 明确声明的例外 --------------------------------------------------


def test_the_torch_stack_is_exempt_because_the_image_builds_it_from_the_cuda_index() -> None:
    locked = {"torch": "2.10.0", "torchvision": "0.25.0", "triton": "3.2.0"}
    installed = {"torch": "2.10.0+cu128", "torchvision": "0.25.0+cu128", "triton": "3.5.0"}
    assert check.drift(locked, installed) == []


def test_the_cuda_runtime_wheels_are_exempt_by_prefix() -> None:
    locked = {"nvidia-cublas-cu12": "12.8.3.14"}
    installed = {"nvidia-cublas-cu12": "12.9.0.0"}
    assert check.drift(locked, installed) == []


def test_lightgbm_is_not_exempt() -> None:
    # 中文说明
    # LightGBM 曾被排除在 Dockerfile 的版本约束之外，结果 4.7 导致构建失败。
    #
    # 现在 Dockerfile 安装的是锁文件指定的确切版本，这个测试确保该约束继续生效。
    """It was carved out of the Dockerfile's constraint once, and 4.7 broke the build.

    The Dockerfile now installs the lock's exact version; this is what holds it.
    """
    assert not check.is_declared_off_lock("lightgbm")


def test_every_carve_out_records_why_it_is_one() -> None:
    assert all(reason.strip() for reason in check.DECLARED_OFF_LOCK.values())


# --- pyproject 覆盖了哪些依赖约束 ------------------------------------------------


def test_an_override_is_read_out_of_pyproject() -> None:
    # 中文说明
    # 这里使用仓库自身的依赖覆盖设置，以便用真实文本检验解析逻辑。
    """The repository's own override, so the parsing is checked against real text."""
    overridden = check.overridden_dependencies(REPO_ROOT / "pyproject.toml")
    assert str(overridden["protobuf"]) == "protobuf>=5.0"


def test_an_overridden_distribution_is_held_to_the_override_not_the_lock() -> None:
    # 中文说明
    # uv 可以强制采用指定的版本约束，pip 没有对应的机制。
    #
    # protobuf 的版本要求被覆盖为 >=5.0，因为 4.x 的 C 扩展在 Python 3.14 上存在元类缺陷。锁文件据此解析出 7.35.0，而 opentelemetry-proto 要求 <7.0，因此用 pip 在镜像内安装时会解析出 6.33.6，这一结果是正确的。
    """uv asserts the version by fiat and pip has no equivalent.

    protobuf is overridden to >=5.0 because 4.x has a C-extension metaclass bug on
    Python 3.14; the lock then resolves 7.35.0 while opentelemetry-proto requires
    <7.0, so a pip install into the image resolves 6.33.6 and is right to.
    """
    override = {"protobuf": Requirement("protobuf>=5.0")}
    locked = {"protobuf": "7.35.0"}

    assert check.drift(locked, {"protobuf": "6.33.6"}) == [("protobuf", "7.35.0", "6.33.6")]
    assert check.drift(locked, {"protobuf": "6.33.6"}, override) == []


def test_an_override_that_the_environment_violates_is_still_drift() -> None:
    # 中文说明
    # 如果直接按包名豁免所有设有覆盖规则的包，就会放过覆盖规则明确排除的版本。
    #
    # 这条覆盖规则正是为了排除 protobuf 4.x 而编写的：该版本的 C 扩展在 Python 3.14 上存在元类缺陷。
    """Exempting an overridden name outright lets through what the override excludes.

    protobuf 4.x is the version the override was written against: it has a C
    extension metaclass bug on Python 3.14.
    """
    override = {"protobuf": Requirement("protobuf>=5.0")}
    assert check.drift({"protobuf": "7.35.0"}, {"protobuf": "4.25.8"}, override) == [
        ("protobuf", ">=5.0", "4.25.8")
    ]


def test_an_override_for_something_not_installed_reports_nothing() -> None:
    assert check.drift({}, {}, {"protobuf": Requirement("protobuf>=5.0")}) == []


def test_an_override_specifier_is_parsed_down_to_the_name(tmp_path: Path) -> None:
    # 中文说明
    # 覆盖项中包含可选依赖和版本约束，比对时需要从中取出包名。
    """An override carries extras and a specifier; the comparison needs the name."""
    path = tmp_path / "pyproject.toml"
    path.write_text('[tool.uv]\noverride-dependencies = ["Some_Pkg[extra]>=1.2", "other!=3"]\n')

    assert set(check.overridden_dependencies(path)) == {"some-pkg", "other"}


def test_a_missing_pyproject_overrides_nothing() -> None:
    assert check.overridden_dependencies(Path("/nonexistent/pyproject.toml")) == {}


# --- 从锁文件读取实际版本，不预设版本 -------------------------------------------


def test_the_repository_lock_parses_and_pins_the_ml4t_libraries() -> None:
    locked = check.locked_versions(REPO_ROOT / "uv.lock")
    assert locked["ml4t-diagnostic"]
    assert locked["polars"]


def test_every_declared_ml4t_floor_is_satisfied_by_the_lock() -> None:
    # 中文说明
    # pyproject 为每个 ml4t-* 依赖的最低版本要求说明了理由，锁定的版本必须达到相应下限。
    #
    # 版本比较使用 `packaging`，不按点号拆分，因为这里涉及的是预发行版本。已报告的案例中，实际版本为 0.1.0a4，最低要求为 0.1.0a6，而仅比较数字分量会将两者判为相等。
    """pyproject states a reason for each ml4t-* floor; the lock has to clear it.

    Compared with `packaging`, not by splitting on dots: the versions that matter
    here are prereleases, and the filed instance was 0.1.0a4 against a 0.1.0a6
    floor - two versions a numeric-component comparison reads as equal.
    """
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    locked = check.locked_versions(REPO_ROOT / "uv.lock")
    requirements = [
        Requirement(dep) for dep in project["project"]["dependencies"] if dep.startswith("ml4t-")
    ]
    assert requirements, "no ml4t-* dependency found in pyproject"
    for requirement in requirements:
        got = locked[check.canonical(requirement.name)]
        assert requirement.specifier.contains(Version(got), prereleases=True), (
            f"uv.lock resolves {requirement.name} {got}, "
            f"which does not satisfy {requirement.specifier}"
        )


def test_the_floor_comparison_can_fail_on_a_prerelease() -> None:
    # 中文说明
    # 用已报告的案例再次检验版本比较逻辑，确认它能识别这个问题。
    """The filed instance, restated against the comparison that has to catch it."""
    assert not Requirement("ml4t-models>=0.1.0a6").specifier.contains(
        Version("0.1.0a4"), prereleases=True
    )
