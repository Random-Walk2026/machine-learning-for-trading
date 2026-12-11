import json
import os
import re
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest
import yaml

from tests import pm_helpers
from tests.pm_helpers import (
    PREVIEW_TRANSLATED_PARAMETERS,
    RECORD_REPLAY,
    RECORD_REWRITE,
    TIER_ON_DEMAND,
    TIER_PER_COMMIT,
    TIER_WEEKLY,
    canonically_refused_parameters,
    check_kernel_routing,
    collect_chapter_notebooks,
    current_test_tier,
    get_record_mode,
    get_reruns,
    get_tier,
    injected_parameters,
    missing_required_env,
    research_preview_parameters,
    resolved_registry_path,
    unreachable_declared_parameters,
    unusable_parameters,
)

REPO_ROOT = Path(__file__).parent.parent


def test_collect_chapter_notebooks_keeps_real_notebooks_and_skips_helpers() -> None:
    notebooks = {path.as_posix() for path in collect_chapter_notebooks(Path("."), range(1, 28))}

    assert "06_strategy_definition/03_case_study_overview.py" in notebooks
    assert "08_financial_features/case_study_feature_summary.py" in notebooks
    assert "11_ml_pipeline/08_ml_backtest_intro.py" in notebooks
    assert "16_strategy_simulation/01_backtest_first_principles.py" in notebooks
    assert "21_rl_execution_hedging/07_backtest_with_impact.py" in notebooks

    # 这些辅助模块与笔记本位于同一目录。这里列出的每个文件目前都存在，
    # 因此测试确实检验了排除逻辑。断言一条已删除的路径不在结果中，
    # 什么也证明不了。
    assert "03_market_microstructure/limit_orderbook.py" not in notebooks
    assert "13_dl_time_series/dl_sequences.py" not in notebooks
    assert "21_rl_execution_hedging/rl_environments.py" not in notebooks
    assert "16_strategy_simulation/_etf_baseline.py" not in notebooks


# ---------------------------------------------------------------------------
# 测试层级 / 重跑次数 / record_mode 辅助函数
# ---------------------------------------------------------------------------


def test_get_tier_defaults_to_per_commit() -> None:
    assert get_tier({}) == TIER_PER_COMMIT
    assert get_tier({"tier": None}) == TIER_PER_COMMIT


def test_get_tier_accepts_valid_values() -> None:
    assert get_tier({"tier": "per_commit"}) == TIER_PER_COMMIT
    assert get_tier({"tier": "weekly"}) == TIER_WEEKLY
    assert get_tier({"tier": "on_demand"}) == TIER_ON_DEMAND


def test_get_tier_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="Invalid tier"):
        get_tier({"tier": "nightly"})


def test_current_test_tier_defaults_to_per_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ML4T_TEST_TIER", raising=False)
    assert current_test_tier() == TIER_PER_COMMIT


def test_current_test_tier_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ML4T_TEST_TIER", "weekly")
    assert current_test_tier() == TIER_WEEKLY
    monkeypatch.setenv("ML4T_TEST_TIER", "on_demand")
    assert current_test_tier() == TIER_ON_DEMAND


def test_current_test_tier_rejects_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ML4T_TEST_TIER", "bogus")
    with pytest.raises(ValueError, match="Invalid ML4T_TEST_TIER"):
        current_test_tier()


def test_get_reruns_default_zero() -> None:
    assert get_reruns({}) == 0


def test_get_reruns_returns_int() -> None:
    assert get_reruns({"reruns": 3}) == 3


def test_get_reruns_rejects_negative_or_nonint() -> None:
    with pytest.raises(ValueError):
        get_reruns({"reruns": -1})
    with pytest.raises(ValueError):
        get_reruns({"reruns": "2"})


def test_get_record_mode_defaults_to_replay() -> None:
    assert get_record_mode({}) == RECORD_REPLAY


def test_get_record_mode_accepts_rewrite() -> None:
    assert get_record_mode({"record_mode": "rewrite"}) == RECORD_REWRITE


def test_get_record_mode_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="Invalid record_mode"):
        get_record_mode({"record_mode": "none"})


# ---------------------------------------------------------------------------
# requires_env — 凭据检查
# ---------------------------------------------------------------------------


def test_missing_required_env_empty_without_declaration() -> None:
    assert missing_required_env({}) == []


def test_missing_required_env_reports_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ML4T_FAKE_KEY", raising=False)

    assert missing_required_env({"requires_env": "ML4T_FAKE_KEY"}) == ["ML4T_FAKE_KEY"]


def test_missing_required_env_treats_blank_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # 中文说明
    # 未设置的 GitHub 密钥在插值时会得到空字符串，变量本身仍然存在。
    """An unset GitHub secret interpolates to the empty string, not to nothing."""
    monkeypatch.setenv("ML4T_FAKE_KEY", "   ")

    assert missing_required_env({"requires_env": "ML4T_FAKE_KEY"}) == ["ML4T_FAKE_KEY"]


def test_missing_required_env_empty_when_all_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ML4T_FAKE_KEY", "Jane Doe jane@example.org")
    monkeypatch.setenv("ML4T_OTHER_KEY", "token")

    assert missing_required_env({"requires_env": ["ML4T_FAKE_KEY", "ML4T_OTHER_KEY"]}) == []


def test_missing_required_env_reports_only_the_absent_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ML4T_FAKE_KEY", "present")
    monkeypatch.delenv("ML4T_OTHER_KEY", raising=False)

    assert missing_required_env({"requires_env": ["ML4T_FAKE_KEY", "ML4T_OTHER_KEY"]}) == [
        "ML4T_OTHER_KEY"
    ]


@pytest.fixture(scope="module")
def overrides() -> dict:
    return yaml.safe_load((Path(__file__).parent / "overrides.yaml").read_text())


def test_credential_gated_notebooks_declare_requires_env_not_skip(overrides: dict) -> None:
    # 中文说明
    # 如果运行笔记本只缺凭据，就必须根据凭据是否齐备来决定是否运行，绝不能无条件跳过。
    #
    # ``skip: true`` 表示无条件跳过，而且是在按层级分派作业后才检查，
    # 因此带有这一标记的笔记本即使在 weekly-external.yml 中也不会执行，
    # 而该工作流正是为了提供这些凭据。
    #
    # 筛选条目时以 ``requires_env`` 为准，而不看 ``skip_reason`` 的具体措辞。
    # 只要声明了凭据要求的条目还设置了 ``skip: true``，不论理由是什么，笔记本都会被无条件跳过。
    # 如果按理由文本匹配，换个说法就会漏检。
    """A notebook blocked only on a credential must be gated, never hard-skipped.

    ``skip: true`` is unconditional and is checked after tier routing, so a
    notebook marked that way stays unexecuted even in weekly-external.yml, which
    exists to supply exactly these credentials.

    Selection is by ``requires_env`` rather than by what ``skip_reason`` happens to
    say: an entry carrying both keys is hard-skipped whatever reason it gives, and
    matching on the reason text would let it through under any other wording.
    """
    hard_skipped_despite_a_gate = {
        key
        for key, value in overrides.items()
        if isinstance(value, dict) and value.get("requires_env") and value.get("skip")
    }

    assert hard_skipped_despite_a_gate == set()


def test_no_entry_declares_a_reason_for_a_skip_it_does_not_take(overrides: dict) -> None:
    # 中文说明
    # 没有 ``skip`` 时，任何代码都不会读取 ``skip_reason`` 的文本。
    #
    # 七处调用都只有在根据 ``skip`` 进入相应分支后，才会读取跳过理由，
    # 所以如果只写理由，所描述的笔记本仍会运行。这样的说明比不写更糟。
    # ``00_holdout_predictions`` 写着“需要已训练模型的注册表
    # （CI 测试数据中未提供）”，实际却执行了注册表中的每个案例研究。
    # 直到运行超时，这个条目看起来都像是已经处理妥当。
    #
    # 如果某项条件决定笔记本不在某个作业中运行，就应把它写在负责分派的键里，即
    # ``requires_env``、``docker_env``、``gpu`` 或 ``tier``。各键本身就能说明要求，
    # 无须另写一遍文字说明。
    """``skip_reason`` without ``skip`` is text nothing reads.

    Every one of its seven call sites reaches it only inside a branch already taken on
    ``skip``, so a reason standing alone describes a notebook that runs anyway. That is
    worse than silence: ``00_holdout_predictions`` carried "Requires trained model
    registry (not available in CI test data)" while executing every case study in the
    registry, and the entry looked accounted for until it timed out.

    What routes a notebook away from a job belongs in the key that does the routing -
    ``requires_env``, ``docker_env``, ``gpu``, ``tier`` - and each says what it needs
    without a second copy in prose.
    """
    reason_without_skip = {
        key
        for key, value in overrides.items()
        if isinstance(value, dict) and value.get("skip_reason") and not value.get("skip")
    }

    assert reason_without_skip == set()


def _executable(tmp_path: Path) -> Path:
    interpreter = tmp_path / "python"
    interpreter.write_text("#!/bin/sh\n")
    interpreter.chmod(0o755)
    return interpreter


def test_check_kernel_routing_passes_when_nothing_is_declared() -> None:
    routing = check_kernel_routing({"timeout": 300})

    assert routing.problem is None
    assert routing.python is None
    assert routing.launcher is None


def test_check_kernel_routing_rejects_a_missing_interpreter() -> None:
    routing = check_kernel_routing({"kernel_python": "/opt/nope/bin/python", "docker_env": "py312"})

    assert routing.problem is not None
    assert "/opt/nope/bin/python" in routing.problem
    assert "py312" in routing.problem


def test_check_kernel_routing_names_no_image_when_the_override_declares_none() -> None:
    # 中文说明
    # `docker_env` 是可选项，提示“请重新构建 None 镜像”比不提示更糟。
    """`docker_env` is optional, and "Rebuild the None image" is worse than silence."""
    routing = check_kernel_routing({"kernel_python": "/opt/nope/bin/python"})

    assert routing.problem is not None
    assert "None" not in routing.problem


def test_check_kernel_routing_rejects_a_launcher_with_no_interpreter() -> None:
    # 中文说明
    # run_notebook 只有在设置了 kernel_python 时才使用内核规格，因此单独指定的启动器
    # 会被忽略且没有提示，笔记本会使用 pytest 的解释器运行。
    """run_notebook gates the kernelspec on kernel_python, so a lone launcher is
    dropped in silence and the notebook runs on the pytest interpreter."""
    routing = check_kernel_routing({"kernel_launcher": "envs/py312/bsts_kernel.py"})

    assert routing.problem is not None
    assert "kernel_python" in routing.problem


def test_check_kernel_routing_rejects_a_missing_launcher(tmp_path: Path) -> None:
    # 中文说明
    # 启动器路径未经检查就写入内核规格的 argv。如果路径有误，内核会在启动时退出，
    # 而错误信息完全不会提及启动器。
    """The launcher goes into the kernelspec argv unchecked; a bad path kills the
    kernel at startup with an error that says nothing about the launcher."""
    routing = check_kernel_routing(
        {
            "kernel_python": str(_executable(tmp_path)),
            "kernel_launcher": "envs/py312/does_not_exist.py",
        }
    )

    assert routing.problem is not None
    assert "does_not_exist.py" in routing.problem


def test_check_kernel_routing_rejects_a_directory(tmp_path: Path) -> None:
    # 中文说明
    # 仅检查执行权限位还不够。对于有搜索权限的目录，os.access(X_OK) 也会返回真，
    # 因此 /opt/bsts/bin 会通过检查，却会在内核启动时失败。
    #
    # 指定了目录说明覆盖配置有误，与镜像是否过时无关，因此错误信息
    # 不能引导运维人员去重新构建镜像。
    """An executable bit is not enough: os.access(X_OK) is true for a searchable
    directory, so /opt/bsts/bin would pass and die at kernel startup.

    A directory is an error in the override, not a stale image, so the message must
    not send the operator off to rebuild one.
    """
    routing = check_kernel_routing({"kernel_python": str(tmp_path), "docker_env": "py312"})

    assert routing.problem is not None
    assert str(tmp_path) in routing.problem
    assert "directory" in routing.problem
    assert "Rebuild" not in routing.problem


def test_check_kernel_routing_rejects_a_file_without_the_executable_bit(tmp_path: Path) -> None:
    # 中文说明
    # 解释器还必须满足另一个条件。例如，COPY 操作如果丢失了权限位，
    # 复制后的 python 文件虽然存在，却无法执行。
    """The other half of the interpreter predicate - e.g. a COPY that dropped the
    mode bits leaves a real python that cannot be run."""
    interpreter = tmp_path / "python"
    interpreter.write_text("#!/bin/sh\n")
    interpreter.chmod(0o644)

    routing = check_kernel_routing({"kernel_python": str(interpreter)})

    assert routing.problem is not None
    assert str(interpreter) in routing.problem


def test_check_kernel_routing_returns_what_it_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 调用方会把这些值直接传给 run_notebook。返回已验证的值，
    # 可以避免调用方重新读取覆盖配置时得出不同的结果。
    #
    # 测试重定向了 REPO_ROOT，以便验证返回值的约定，避免依赖仓库布局。
    # 否则，只要移动实际的启动器，专门用来验证参数是否正确传递的
    # 这项测试就会失败。
    """The call site passes these straight to run_notebook, so returning them
    keeps it from reading the overrides differently from what was checked.

    REPO_ROOT is redirected so this asserts the return contract rather than the
    repo layout - otherwise relocating the real launcher fails the one test whose
    job is to prove the wiring.
    """
    monkeypatch.setattr(pm_helpers, "REPO_ROOT", tmp_path)
    interpreter = _executable(tmp_path)
    launcher = tmp_path / "envs" / "py312" / "kernel.py"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("")

    routing = check_kernel_routing(
        {"kernel_python": str(interpreter), "kernel_launcher": "envs/py312/kernel.py"}
    )

    assert routing.problem is None
    assert routing.python == str(interpreter)
    assert routing.launcher == launcher


def test_every_declared_kernel_launcher_resolves(overrides: dict) -> None:
    # 中文说明
    # 启动器是否存在可以静态检查，其他地方都没有做这项检查。
    #
    # `check_kernel_routing` 只会针对 Docker 作业选中的笔记本运行，而 CI
    # 通过 `-k` 筛选笔记本，因此未选中条目里的启动器即使已经移位或路径拼错，
    # 也不会被发现。解释器能否执行取决于镜像，无法用这种方式全面检查，
    # 但启动器就在仓库中。
    """Launcher existence is checkable statically, and nothing else checks it.

    `check_kernel_routing` only runs for a notebook a Docker job selects, and CI
    selects under `-k`, so a moved or mistyped launcher in an unselected entry stays
    invisible. The interpreter cannot be swept this way - its executability depends
    on the image - but the launcher lives in the repo.
    """
    unresolvable = {
        key: value["kernel_launcher"]
        for key, value in overrides.items()
        if isinstance(value, dict)
        and value.get("kernel_launcher")
        and check_kernel_routing(
            {"kernel_python": sys.executable, "kernel_launcher": value["kernel_launcher"]}
        ).problem
    }

    assert unresolvable == {}


def test_no_override_declares_a_launcher_without_an_interpreter(overrides: dict) -> None:
    # 中文说明
    # 检查直接调用实际函数，无须复制其判断条件，因此运行时一旦不再应用某条规则，
    # 全面检查也不会继续断言该规则成立。对于未设置 `kernel_python` 的条目，
    # 执行流程不会进入检查可执行性的分支，因此这项测试
    # 不依赖镜像。
    """Driven through the real function rather than a copy of its predicate, so the
    sweep cannot keep asserting a rule the runtime has stopped applying. Entries
    without `kernel_python` never reach the executability branch, so this stays
    independent of the image."""
    rejected = {
        key
        for key, value in overrides.items()
        if isinstance(value, dict)
        and not value.get("kernel_python")
        and check_kernel_routing({"kernel_launcher": value.get("kernel_launcher")}).problem
    }

    assert rejected == set()


# ---------------------------------------------------------------------------
# Papermill 参数可达性。
#
# Papermill 接受任意参数名，即使笔记本根本用不到该参数也不会提示。
# 因此，如果覆盖配置指定了一个笔记本从未绑定的变量，
# 尽管文件中记着缩减设置，笔记本仍会按生产环境的默认值运行。
# 截至 2026-07-30，已有 113 个条目以这种方式累积了 292 个参数名，
# 其中甚至有整章的条目指向已经不存在的笔记本。
# 这两项全面检查可防止问题再次出现。
# 它们不设允许列表，因为引入豁免清单，就会让问题再次悄无声息地过去，
# 而这正是设立检查要解决的问题。
#
# 这些检查还要求配置文件保持展开形式。文件原有三个 `&id001` 形式的锚点，
# 使 18 个笔记本分组共用配置块。只要针对某个笔记本删减配置，
# 同组其他五个笔记本的配置也会随之改变，却没有任何提示。
# ---------------------------------------------------------------------------


def test_every_override_key_names_a_notebook(overrides: dict) -> None:
    # 中文说明
    # 匹配不到任何 `.py` 文件的键不会配置任何笔记本。
    #
    # `get_overrides` 按当前运行的笔记本路径查找条目，因此匹配不到笔记本的键
    # 永远不会被读取，其超时设置、`skip` 和参数
    # 都不会生效。有两个 `data/*/dataset_card` 条目原本用于将下载数据的笔记本
    # 排除在每次提交的测试层级之外，但条目中的路径比对应笔记本的实际位置高了一层目录，
    # 因此每次提交仍会运行这些笔记本。
    """A key that matches no `.py` configures nothing.

    `get_overrides` looks an entry up by the path of the notebook being run, so a
    key nobody matches is never read: its timeout, its `skip` and its parameters
    all go nowhere. Two `data/*/dataset_card` entries meant to hold a download
    notebook out of the per-commit tier sat one directory above the notebook they
    named, which therefore ran every commit.
    """
    orphaned = sorted(key for key in overrides if not (REPO_ROOT / f"{key}.py").exists())

    assert orphaned == []


@pytest.mark.parametrize("research_preview", [True, False], ids=["preview", "canonical"])
def test_every_declared_parameter_reaches_its_notebook(
    overrides: dict, research_preview: bool
) -> None:
    # 中文说明
    # 在两条执行路径上，`parameters` 块中的每个参数都必须在 papermill 注入后仍能传到笔记本。
    #
    # 全面检查直接调用 `unusable_parameters`，不另行复制其判断条件，
    # 因此不会继续断言辅助函数已不再应用的规则。
    #
    # 测试按层级参数化，因为有两处代码读取 `tests/overrides.yaml`，而它们
    # 注入参数的方式不同。冒烟测试路径调用 `run_notebook(research_preview=True)`，
    # 其中 `_collect_preview_reductions` 将 MAX_FOLDS 和 MAX_SYMBOLS 并入 PREVIEW_REDUCTIONS。
    # `tests/generate_intermediates.py:315` 传入 False，参数会按原名传递，
    # papermill 则会丢弃参数单元格中未声明的参数。正因为只检查预览路径，
    # `us_equities_panel` 的 06 和 07 才一直保留着测试夹具生成器无法应用的缩减设置。
    # 2026-09-06，两者都按未缩减的规模运行，随后 06_linear 失败，
    # 因为第 0 折的训练窗口只有 223 个交易日，短于 `model_based.regime` 声明的
    # 756 个交易日的预热期，导致设计矩阵中有 19 个已声明特征的值
    # 全部缺失。
    """Every name in a `parameters` block must survive papermill's injection, on both paths.

    Driven through `unusable_parameters` rather than a copy of its predicate, so
    the sweep cannot go on asserting a rule the helper has stopped applying.

    Parametrised over the tier because `tests/overrides.yaml` has two consumers and they
    inject differently. The smoke path calls `run_notebook(research_preview=True)`, where
    `_collect_preview_reductions` folds MAX_FOLDS and MAX_SYMBOLS into PREVIEW_REDUCTIONS;
    `tests/generate_intermediates.py:315` passes False, where they are passed through by
    name and papermill drops any the parameters cell does not declare. Asking only the
    preview question is what let `us_equities_panel` 06 and 07 carry a reduction the
    fixture generator could not apply: both ran unreduced on 2026-09-06, and 06_linear
    then failed because fold 0's 223-session training window is shorter than the
    756-session burn-in `model_based.regime` declares, leaving 19 declared features
    entirely missing from its design matrix.
    """
    assert unreachable_declared_parameters(overrides, research_preview=research_preview) == {}


def test_an_entry_whose_shape_is_not_understood_is_refused_rather_than_skipped() -> None:
    # 中文说明
    # 上面的全面检查曾用 `isinstance(value.get("parameters"), dict)` 筛选条目。
    #
    # 其他形式的条目，无论是列表、字符串还是含有未知键的条目，都会被略过，
    # 而不会导致检查失败。略过条目与检查后确认无误返回的都是同一个空字典。
    # 这个仓库在 2026-09-07 查出的每个缺陷都属于这种情况：
    # 防护检查位于某个参数绕过的分支里，CI 门禁只统计失败次数而把缺失的检查算作通过，
    # 测试夹具断言某个网格成立却无法实际生成它。
    # 永远不会触发的检查比没有检查更糟，因为它仍然会报告结果。
    #
    # 这里的每个条目都实际声明了一个 `case_studies/etfs/06_linear` 无法接收的参数，
    # 因此逐项检查就会失败，跳过这些条目反而会通过。
    """The sweep above filtered on `isinstance(value.get("parameters"), dict)`.

    Anything else - a list, a string, a key it did not know - was dropped from the sweep
    rather than failed by it, and a dropped entry returns the same empty dict as one that
    was checked and found clean. That is the shape of every defect this repository spent
    2026-09-07 finding: a guard in a branch a parameter skipped, a CI gate counting
    failures where an absent check reads as a pass, a fixture asserting a grid it could
    not realize. A check that cannot fire is worse than no check, because it reports.

    Every entry here declares a real parameter that `case_studies/etfs/06_linear` cannot
    take, so a sweep that examines them fails and a sweep that skips them passes.
    """
    for shape in (
        {"parameters": ["NOT_A_MAPPING"]},
        {"parameters": {"NOT_DECLARED_ANYWHERE": 1}, "invocations": [{"id": "a"}]},
        {"invocations": {"id": "a", "parameters": {"NOT_DECLARED_ANYWHERE": 1}}},
        {"invocations": [{"parameters": {"NOT_DECLARED_ANYWHERE": 1}}]},
        {"invocations": [{"id": "a", "parameters": {"NOT_DECLARED_ANYWHERE": 1}, "timeout": 5}]},
    ):
        with pytest.raises((TypeError, ValueError)):
            unreachable_declared_parameters(
                {"case_studies/etfs/06_linear": shape}, research_preview=True
            )


def test_a_named_invocation_is_swept_like_any_other_parameter_block() -> None:
    # 中文说明
    # 报告的名称还会标明具体是哪一次运行，而不只给出笔记本的名称。
    """And the name it reports is the run's, not only the notebook's."""
    unreachable = unreachable_declared_parameters(
        {
            "case_studies/etfs/06_linear": {
                "invocations": [
                    {"id": "reachable", "parameters": {"MAX_FOLDS": 2}},
                    {"id": "unreachable", "parameters": {"NOT_DECLARED_ANYWHERE": 1}},
                ]
            }
        },
        research_preview=True,
    )
    assert list(unreachable) == ["case_studies/etfs/06_linear[unreachable]"]


def _accepted_reduction_fields() -> tuple[set[str], set[str]]:
    # 中文说明
    # 至少一个模型族接受的所有缩减键，以及 DML 解析器要求的四个键。
    #
    # 这些键从 `case_studies/utils/preview_fields.py` 导入，各模型族的解析器也从该模块
    # 读取自己的字段集合。这里无需重新列举，因为检查逻辑与解析器共用同一个对象，
    # 解析器弃用的名称也就不会再通过检查。这些集合独立于解析器存放，
    # 因为五个模型族模块中有四个在模块作用域导入 `torch`，
    # 而这个作业没有安装 torch。
    """Every reduction key some family accepts, and the four the DML resolver requires.

    Imported from `case_studies/utils/preview_fields.py`, the module each family resolver
    reads its own set from, rather than restated here: the guard and the resolver share one
    object, so the guard cannot go on accepting a name its consumer has dropped. The sets sit
    apart from the resolvers because four of the five family modules import `torch` at module
    scope and this job has no torch.
    """
    from case_studies.utils.preview_fields import (
        DML_PREVIEW_FIELDS,
        GBM_PREVIEW_FIELDS,
        LATENT_PREVIEW_FIELDS,
        LINEAR_PREVIEW_FIELDS,
        SEQUENCE_PREVIEW_FIELDS,
        TABM_PREVIEW_FIELDS,
    )

    return set().union(
        DML_PREVIEW_FIELDS,
        GBM_PREVIEW_FIELDS,
        LATENT_PREVIEW_FIELDS,
        LINEAR_PREVIEW_FIELDS,
        SEQUENCE_PREVIEW_FIELDS,
        TABM_PREVIEW_FIELDS,
    ), set(DML_PREVIEW_FIELDS)


def _declared_reductions(overrides: dict) -> dict[str, dict]:
    return {
        key: value["parameters"]["PREVIEW_REDUCTIONS"]
        for key, value in overrides.items()
        if isinstance(value, dict)
        and isinstance(value.get("parameters"), dict)
        and isinstance(value["parameters"].get("PREVIEW_REDUCTIONS"), dict)
    }


def test_every_declared_reduction_key_is_one_some_family_accepts(overrides: dict) -> None:
    # 中文说明
    # 如果缩减键拼错了，测试必须在这里报错，不能等到超时才暴露问题。
    #
    # 各模型族的解析器都会拒绝自身集合以外的键，但这发生在运行期间，
    # 此时拟合计划已经生成。在 CI 中，这表现为 papermill 的单元格执行超时，
    # 之前就曾因此被误判为测试偶发失败，而且单凭耗时也无法将它
    # 与资源争用区分开来。无需执行任何笔记本就能判断键名是否合法，
    # 所以这里采用静态检查。
    """A misspelled reduction key must fail here rather than as a timeout.

    Each family resolver rejects a key outside its own set, but it does so inside the run,
    after the fit has been planned. In CI that surfaces as a papermill per-cell timeout and
    reads as flakiness - which is the confusion it caused, and it is not
    distinguishable from contention by timing. The name is knowable without running
    anything, so it is checked without running anything.
    """
    accepted, _ = _accepted_reduction_fields()
    unknown = {
        key: sorted(set(reductions) - accepted)
        for key, reductions in _declared_reductions(overrides).items()
        if set(reductions) - accepted
    }

    assert unknown == {}


# 记录哪些测试夹具条目调高了预设补丁已经压低的值，以及为何值得付出额外开销。
# `tests/preset_patches.py` 会修改 `tests/conftest.py:390` 创建的 `case_studies/config/`
# 副本，而 `overrides.yaml` 使用该副本运行，因此这里声明的缩减值
# 会取代补丁设置的值，并不会在其基础上进一步缩减。有时调高是合理的，
# 因为只有这样才能保留笔记本*着重演示*的维度，但这涉及运行成本的取舍。
# 如果条目没有说明，调高数值看上去也像是在缩减规模。
#
# 这项检查不涵盖 `tests/smoke.yaml`，也不应涵盖它。执行该文件的 `scripts/nb-run.sh`
# 不会应用任何补丁，因此其中的值以标准预设为比较基准。
RAISES_THE_PATCHED_PRESET = {
    "case_studies/cme_futures/07_gbm": (
        "20 iterations every 10 against the patched 2 every 1. Publishing more than one "
        "checkpoint is the dimension this notebook demonstrates, and the entry prices the "
        "fit against production's 500 every 50."
    ),
    "case_studies/nasdaq100_microstructure/07_gbm": "As cme_futures/07_gbm.",
    "case_studies/sp500_options/07_gbm": "As cme_futures/07_gbm.",
    "case_studies/us_firm_characteristics/06_gbm": "As cme_futures/07_gbm.",
}


def _patched_preset_floor() -> dict[str, float]:
    # 中文说明
    # 各预设补丁为每个数值键设置的最大值。
    #
    # 无论条目最终对应哪个 `config/<model_type>/` 目录，只要声明值高于这个最大值，
    # 就一定是调高了；如果不超过最小值，就一定没有调高。因此比较时无需建立
    # 笔记本文件主名到模型目录的映射。如果靠文件主名推断这层映射，
    # 碰到下一个命名方式不同的笔记本就会出错。
    """The largest value any preset patch gives each numeric key.

    A declared value above it is a raise whichever `config/<model_type>/` directory the entry
    resolves to, and one at or below the smallest cannot be - so the comparison needs no map
    from a notebook stem to a model directory, which is the part a stem heuristic gets wrong
    on the next notebook named differently.
    """
    from tests.preset_patches import _TEST_PRESET_PATCHES

    floor: dict[str, float] = {}
    for patches in _TEST_PRESET_PATCHES.values():
        for key, value in patches.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                floor[key] = max(floor.get(key, value), value)
    return floor


def _raised_keys(reductions: dict, floor: dict[str, float]) -> list[str]:
    return sorted(
        name
        for name, value in reductions.items()
        if name in floor
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value > floor[name]
    )


def test_a_reduction_that_raises_the_patched_preset_says_why(overrides: dict) -> None:
    # 中文说明
    # 如果测试夹具的值高于补丁调整后的预设值，就必须有人写明为何值得付出额外开销。
    """A fixture value above the patched preset is a cost decision someone writes down."""

    floor = _patched_preset_floor()
    undeclared = {
        key: _raised_keys(reductions, floor)
        for key, reductions in _declared_reductions(overrides).items()
        if _raised_keys(reductions, floor) and key not in RAISES_THE_PATCHED_PRESET
    }

    assert undeclared == {}


def test_every_entry_that_claims_a_raise_still_makes_one(overrides: dict) -> None:
    # 中文说明
    # 反过来也要检查：值调低后，原先解释为何调高的文字就过时了。
    #
    # 若无这项检查，表中的记录就会只增不减。即使某个条目的值已降到补丁设定值以下，
    # 表里仍会留着一行说明，把它的运行成本说得比实际更高。
    """The other direction: a reason left behind after the value came down is stale prose.

    Without this the table only ever grows, and an entry reduced back under the patch keeps a
    row saying it costs more than it does.
    """

    floor = _patched_preset_floor()
    declared = _declared_reductions(overrides)
    stale = [
        key
        for key, reason in RAISES_THE_PATCHED_PRESET.items()
        if not reason.strip() or key not in declared or not _raised_keys(declared[key], floor)
    ]

    assert stale == []


def test_a_causal_reduction_declares_all_four_fields(overrides: dict) -> None:
    # 中文说明
    # DML 解析器要求四个字段齐全，只提供部分字段比完全不提供映射更糟。
    #
    # `resolve_causal_request` 会拒绝这四个字段以外的键，也会拒绝缺少任何一个字段的映射。
    # 因为预览配置若省略 `max_samples`，解析器就会在预览层级下选取*全部*
    # 样本。这次运行按冒烟测试估算成本，实际开销却相当于一次标准运行。
    # 检查通过笔记本是否提交 `study.causal(` 请求来识别这些条目，无需依赖文件主名，
    # 因此笔记本改名后仍在检查范围内。
    """The DML resolver requires its four fields, and a partial mapping is worse than none.

    `resolve_causal_request` rejects a key outside its four and also rejects a mapping
    missing one, because a preview that omits `max_samples` would resolve the *full*
    population under a preview tier - a run priced as a smoke test that costs a canonical
    one. Entries are identified by the notebook submitting a `study.causal(` request rather
    than by their stem, so a renamed notebook stays covered.
    """
    _, dml_fields = _accepted_reduction_fields()
    incomplete = {}
    for key, reductions in _declared_reductions(overrides).items():
        source_path = REPO_ROOT / f"{key}.py"
        if not source_path.exists():
            continue
        if "study.causal(" not in source_path.read_text(encoding="utf-8"):
            continue
        if set(reductions) != dml_fields:
            incomplete[key] = sorted(reductions)

    assert incomplete == {}


# 这里列出模型条目使用的交叉验证折集合不一致的案例研究，并说明具体差异。
# 这项测试严格断言，存在差异的案例集合必须与清单完全相同。要新增案例就必须新增一行记录，
# 而一旦某个案例的条目改为使用相同的折，就必须删掉对应的记录。
#
# 值得检查这一点，因为单看任何一个条目都看不出折集合不一致的代价。模型分析笔记本
# 先对每个模型各折的信息系数（IC）取平均，再按均值排名。
# `case_studies/etfs/13_model_analysis.py` 说明了各模型使用不同的折进行拟合时会有什么后果：
# 某个模型“在那些折上的日度 IC 未定义，因此计算均值时使用的折数比其他模型少，
# 算出来的均值也就不是同一个量”。两个模型用了两折，第三个模型用了八折，
# 比较时却把这些数值当成了同一口径的结果。
#
# `etfs` 曾在这份清单中。它的 `11c_conditional_autoencoder` 和 `11e_supervised_autoencoder`
# 运行了预置的全部八折，而其他九个 etfs 条目只运行两折。在 `e2e649ed` 这次运行中，
# 这两个条目分别用时 501 s 和 521 s，所属的 `cs-etfs` 作业总耗时 3,041 s，是整个作业矩阵中最长的。
# 除了这部分开销，两者的 IC 与同组其他模型的 IC 也不再是同一口径的量。
FOLD_SETS_DISAGREE = {
    "nasdaq100_microstructure": (
        "06_linear and 07_gbm declare [0], the four sequence entries declare [0, 1]. Nothing "
        "compares them today because both linear entries carry a skip, so the disagreement "
        "costs nothing until that skip lifts."
    ),
    "us_firm_characteristics": (
        "05_linear and 06_gbm declare [0], 07_tabular_dl and 08a through 08d declare [0, 1], "
        "and 10_model_analysis ranks all of them together."
    ),
}


def _declared_fold_sets(overrides: dict, dml_fields: set[str]) -> dict[str, set[str]]:
    # 中文说明
    # 按案例研究汇总各模型条目声明的不同交叉验证折集合。
    #
    # 未声明也有明确含义。如果条目没有声明 `folds`，
    # 就会运行测试夹具预置的每一折，因此与明确指定两折的同组条目不一致。
    # 此处排除 DML 条目，因为其解析器接受的是表示折数的 `n_folds`，
    # 并且明确拒绝 `folds`。这些条目由 `test_a_causal_reduction_declares_all_four_fields` 检查。
    """Per case study, the distinct fold declarations its model entries make.

    A missing declaration is a value rather than an absence: an entry that declares no `folds`
    runs every fold the fixture seeded, which is what puts it out of step with a sibling that
    named two. DML entries are excluded because their resolver takes `n_folds`, a count, and
    refuses `folds` outright - `test_a_causal_reduction_declares_all_four_fields` covers them.
    """
    per_case: dict[str, set[str]] = {}
    for key, reductions in _declared_reductions(overrides).items():
        parts = key.split("/")
        if len(parts) != 3 or parts[0] != "case_studies":
            continue
        if set(reductions) == dml_fields:
            continue
        declared = reductions.get("folds")
        per_case.setdefault(parts[1], set()).add(
            "every seeded fold" if declared is None else repr(list(declared))
        )
    return per_case


def test_one_case_study_fits_its_models_on_one_set_of_folds(overrides: dict) -> None:
    _, dml_fields = _accepted_reduction_fields()
    disagreeing = {
        case: sorted(values)
        for case, values in _declared_fold_sets(overrides, dml_fields).items()
        if len(values) > 1
    }

    assert sorted(disagreeing) == sorted(FOLD_SETS_DISAGREE)


def _fold_overrides(**per_entry: dict) -> dict:
    return {
        f"case_studies/synthetic/{stem}": {"parameters": {"PREVIEW_REDUCTIONS": reductions}}
        for stem, reductions in per_entry.items()
    }


def test_an_undeclared_fold_set_disagrees_with_a_declared_one() -> None:
    # 中文说明
    # 这就是 etfs 条目曾经遇到的情况，也是读者最不容易察觉的一种。
    #
    # 两个条目看上去都缩减了规模，因为它们各自都设置了 `max_symbols`，
    # 但只有查看测试夹具才能知道第二个条目究竟会运行多少折。
    """The case the etfs entries were in, which is the one a reader is least likely to see.

    Both entries look reduced - each carries a `max_symbols` - and only the fixture says how
    many folds the second one runs.
    """
    _, dml_fields = _accepted_reduction_fields()
    overrides = _fold_overrides(
        a_pca={"folds": [0, 1], "max_symbols": 6},
        b_cae={"max_symbols": 6},
    )

    assert _declared_fold_sets(overrides, dml_fields) == {
        "synthetic": {"[0, 1]", "every seeded fold"}
    }


def test_two_different_declared_fold_sets_disagree() -> None:
    _, dml_fields = _accepted_reduction_fields()
    overrides = _fold_overrides(
        a_linear={"folds": [0], "max_symbols": 6},
        b_gbm={"folds": [0, 1], "max_symbols": 6},
    )

    assert _declared_fold_sets(overrides, dml_fields) == {"synthetic": {"[0]", "[0, 1]"}}


def test_a_causal_entry_is_not_read_as_a_fold_disagreement() -> None:
    # 中文说明
    # DML 解析器使用的参数名是 `n_folds`，它会拒绝 `folds`。
    #
    # 如果不排除这类条目，每个包含因果分析笔记本的案例研究都会被判为折集合不一致，
    # 尽管触发判定的原因与折本身毫无关系。
    """`n_folds` is the DML resolver's own spelling, and it refuses `folds`.

    Without the exclusion every case study carrying a causal notebook would read as
    disagreeing, for a reason that is not about folds at all.
    """
    _, dml_fields = _accepted_reduction_fields()
    overrides = _fold_overrides(
        a_linear={"folds": [0, 1], "max_symbols": 6},
        b_causal_dml=dict.fromkeys(dml_fields, 2),
    )

    assert _declared_fold_sets(overrides, dml_fields) == {"synthetic": {"[0, 1]"}}


def test_requested_configurations_survive_the_fixture_trim(overrides: dict) -> None:
    # 中文说明
    # `CONFIG_NAMES` 中指定的每个配置都必须仍在测试夹具的配置清单中。
    #
    # `preset_patches._trim_label_configs` 会改写测试夹具中每个
    # `config/training/fwd_*.yaml` 的副本，对 `_TRIM_FAMILIES` 中的每个模型族，
    # 保留其前 `_MAX_CONFIGS_PER_FAMILY` 个条目。`generate_intermediates.py` 和 `conftest.py`
    # 都会调用它。只要名称不在裁剪后的清单中，`load_model_configs` 就会抛出异常，
    # 因此如果覆盖配置指定了已裁掉的配置，整个阶段都会失败，
    # 无法达到缩小运行范围的目的。
    #
    # 此前没有任何检查发现这个问题。`us_equities_panel/07_gbm` 请求 `leaves_31_mse`，裁剪后
    # 保留的却是 `default_mse` 和 `default_mae`。这个条目既有错，又从未得到测试，
    # 因为每次重新生成数据，只要运行到这里，前面的 `06_linear` 都会先失败，
    # 导致这个名称从未被解析。
    #
    # 测试现在*实际执行*裁剪。过去测试自己保留 `configs[:_MAX_CONFIGS_PER_FAMILY]`，
    # 等于把规则又写了一遍，无法检验规则本身。后来裁剪逻辑改为从整个清单中选取配置，
    # 不再只取开头的几项，测试里的副本却仍然只取开头。结果，
    # 尽管 `us_equities_panel/06_linear` 请求的 `ridge_a0.001` 已不在清单中，
    # 测试依旧通过。现在把清单复制到临时目录后调用 `_trim_label_configs`，
    # 一旦配置依赖裁剪逻辑不再遵循的规则，测试就会失败。
    """A `CONFIG_NAMES` entry must name a configuration the fixture's menu still declares.

    `preset_patches._trim_label_configs` rewrites the fixture's copy of every
    `config/training/fwd_*.yaml`, keeping the first `_MAX_CONFIGS_PER_FAMILY` entries of
    each family in `_TRIM_FAMILIES`, and both `generate_intermediates.py` and `conftest.py`
    call it. `load_model_configs` raises on any name the resulting menu does not declare, so
    an override naming a configuration the trim removed is a failed stage rather than a
    narrower one.

    Nothing checked this. `us_equities_panel/07_gbm` asked for `leaves_31_mse` while the trim
    kept `default_mse` and `default_mae`, and the entry was wrong and untested at the same
    time: `06_linear` failed ahead of it on every regeneration that reached that far, so the
    name was never resolved.

    The trim is *run*, not restated. This test used to keep `configs[:_MAX_CONFIGS_PER_FAMILY]`
    itself, which is a second copy of the rule rather than a check on it: when the trim changed
    to span the menu instead of taking its head, the copy went on describing the head and the
    test passed while `us_equities_panel/06_linear` was asking for a `ridge_a0.001` the menu no
    longer declared. Copying the menus into a tmp dir and calling `_trim_label_configs` is what
    makes this fail on a rule the trim no longer follows.
    """
    from tests.preset_patches import _trim_label_configs

    def declared_after_trim(case_study: str, labels: list[str] | None) -> set[str]:
        menus = REPO_ROOT / "case_studies" / case_study / "config" / "training"
        with tempfile.TemporaryDirectory() as scratch:
            trimmed = Path(scratch) / "training"
            trimmed.mkdir()
            for menu in sorted(menus.glob("*.yaml")):
                shutil.copy2(menu, trimmed / menu.name)
            _trim_label_configs(Path(scratch))

            names: set[str] = set()
            for menu in sorted(trimmed.glob("*.yaml")):
                if labels and menu.stem not in labels:
                    continue
                for configs in (yaml.safe_load(menu.read_text()) or {}).values():
                    if isinstance(configs, list):
                        names |= {c["name"] if isinstance(c, dict) else c for c in configs}
            return names

    missing = {}
    for key, value in overrides.items():
        if not isinstance(value, dict):
            continue
        params = value.get("parameters") or {}
        requested = params.get("CONFIG_NAMES")
        if not requested:
            continue
        case_study = key.split("/")[1]
        if not (REPO_ROOT / "case_studies" / case_study / "config" / "training").is_dir():
            continue
        absent = sorted(set(requested) - declared_after_trim(case_study, params.get("LABELS")))
        if absent:
            missing[key] = absent

    assert missing == {}


def test_resolved_registry_path_follows_the_tier_the_harness_binds(tmp_path: Path) -> None:
    # 中文说明
    # 调用方为其创建快照的路径，必须与该层级运行时实际打开的路径相同。
    #
    # 断言使用 ``Study.storage_root`` 作为基准，无需另写一遍 ``.preview``，
    # 因此两者不会逐渐出现偏差。工作区决定将预览运行的结果写到哪里，
    # 测试框架就必须向调用方返回相应路径。此前 ``test_model_registry.py``
    # 指定的是标准路径，导致迁移后的笔记本虽然已正常登记训练运行，
    # 却报告“未找到训练运行记录”。
    """The path a caller snapshots must be the one the run under that tier opens.

    Asserted against ``Study.storage_root`` rather than against a second spelling of
    ``.preview``, so the two cannot drift: whatever the workspace decides a preview run
    writes under is what the harness has to hand its caller. Naming the canonical path
    in ``test_model_registry.py`` instead is what made migrated notebooks report
    "found no training run" while having registered normally.
    """
    from case_studies.research import Study
    from tests.test_research_workspace import _seed_release

    release = _seed_release(tmp_path)
    workspace = tmp_path / "workspace"
    study = Study.open("etfs", workspace=workspace, release_root=release)

    py = _notebook(
        tmp_path / "nb",
        '# %%\nimport os\n\n# %% tags=["parameters"]\n'
        'EXECUTION_TIER = "canonical"\nWORKSPACE: str = ""\n\n'
        "# %%\nprint(EXECUTION_TIER, WORKSPACE)\n",
    )
    injected = research_preview_parameters(py, None, workspace)
    assert injected["EXECUTION_TIER"] == "preview"

    resolved = resolved_registry_path(py, workspace, "etfs", research_preview=True)
    assert resolved == study.storage_root("preview") / "run_log" / "registry.db"


def test_resolved_registry_path_stays_canonical_for_an_unmigrated_notebook(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 未声明层级的笔记本不会迁移，其注册表也保留在原处。
    """A notebook that declares no tier is not moved, so neither is its registry."""
    py = _notebook(
        tmp_path / "nb",
        '# %%\nimport os\n\n# %% tags=["parameters"]\nMAX_SYMBOLS = 5\n\n'
        "# %%\nprint(MAX_SYMBOLS)\n",
    )

    assert resolved_registry_path(py, tmp_path, "etfs", research_preview=True) == (
        tmp_path / "etfs" / "run_log" / "registry.db"
    )


def _notebook(tmp_path: Path, body: str) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    py = tmp_path / "notebook.py"
    py.write_text(body)
    return py


def _paired_notebook(tmp_path: Path, body: str) -> Path:
    # 中文说明
    # 生成 `.py` 文件及同目录下配套的 `.ipynb` 文件，因为 papermill 只读取笔记本文件。
    #
    # `_notebook` 只写源文件，这对 AST 分析已经足够。要检查 papermill
    # 能否识别某项声明，需要让 papermill 自己读取，而它接受的是笔记本文件，
    # 因此测试这项检查时必须成对生成这两个文件。
    #
    # 这里使用 `nbformat` 写入文件，无需通过 shell 调用 `jupytext --set-kernel python3`。
    # 该命令要求已注册 `python3` 内核规格。工作站上有这项规格，CI 运行器上却没有，
    # 因此在 CI 中该命令会以状态码 1 退出，连带使这三项测试失败。这里直接声明内核规格，
    # 因为 papermill 会读取它来选择语言转换器，而这些测试对笔记本的依赖
    # 仅限于此。
    """A `.py` and the `.ipynb` beside it, because papermill only reads the notebook.

    `_notebook` writes the source alone, which is all the AST analysis needs. The
    papermill-visibility check asks papermill itself, and papermill takes a notebook, so a test
    for that check has to produce the pair.

    Written with `nbformat` rather than by shelling out to `jupytext --set-kernel python3`, which
    needs a registered `python3` kernelspec: that exists on a workstation and not on the CI
    runner, where the call exits 1 and takes these three tests with it. The kernelspec is declared
    here instead, because it is what papermill reads to choose a language translator - the only
    thing about the notebook these tests depend on.
    """
    py = _notebook(tmp_path, body)
    cells = []
    for chunk in body.split("# %%"):
        chunk = chunk.strip("\n")
        if not chunk:
            continue
        tags = ["parameters"] if chunk.startswith(' tags=["parameters"]') else []
        source = chunk.split("\n", 1)[1] if chunk.startswith(" ") else chunk
        cells.append(
            {
                "id": f"cell{len(cells)}",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"tags": tags},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            }
        )
    py.with_suffix(".ipynb").write_text(
        json.dumps(
            {
                "cells": cells,
                "metadata": {
                    "kernelspec": {
                        "display_name": "Python 3",
                        "language": "python",
                        "name": "python3",
                    },
                    "language_info": {"name": "python"},
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        )
    )
    return py


_VISIBILITY_BODY = '# %% tags=["parameters"]\n{decl}\n\n# %%\nprint({name})\n'


def test_unusable_parameters_rejects_a_union_annotated_declaration(tmp_path: Path) -> None:
    # 中文说明
    # papermill 无法识别 `X: int | None = None`，因此覆盖值始终不会生效。
    #
    # 笔记本会读取这个名称，而且从不重新绑定它，所以这个辅助模块中的其他检查
    # 都能通过。实际的失败发生得更早：papermill 只是按 `=` 拆分单元格中的各行，
    # 并不解析语法，因此无法识别 `|`，也就不会注入任何值。2026-08-30
    # 在 `etfs/17_costs` 上实测时发现，`TOP_N_COMBOS: 2` 已被丢弃，没有任何提示。
    """`X: int | None = None` is invisible to papermill, so the override never lands.

    The notebook reads the name and never rebinds it, so every other test in this helper
    passes it. What fails is earlier than any of them: papermill splits the cell's lines on
    `=` rather than parsing them, cannot read the `|`, and injects nothing. Measured
    2026-08-30 on `etfs/17_costs`, where `TOP_N_COMBOS: 2` had been silently discarded.
    """
    py = _paired_notebook(
        tmp_path,
        _VISIBILITY_BODY.format(decl="TOP_N_COMBOS: int | None = None", name="TOP_N_COMBOS"),
    )

    assert "papermill cannot see it" in unusable_parameters(py, ["TOP_N_COMBOS"])["TOP_N_COMBOS"]


def test_unusable_parameters_rejects_an_equals_sign_in_a_trailing_comment(tmp_path: Path) -> None:
    # 中文说明
    # `TOP_K = 0  # 0 = the smallest k` 会在错误的位置被拆分，因此整条声明都会被丢弃。
    """`TOP_K = 0  # 0 = the smallest k` splits in the wrong place, and is dropped."""
    py = _paired_notebook(
        tmp_path,
        _VISIBILITY_BODY.format(decl="TOP_K = 0  # 0 = the smallest feasible k", name="TOP_K"),
    )

    assert "papermill cannot see it" in unusable_parameters(py, ["TOP_K"])["TOP_K"]


def test_unusable_parameters_accepts_the_forms_that_carry_the_same_meaning(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 这两种缺陷都可以在保留说明文字的前提下修复：去掉联合类型注解，把行尾注释移到上一行。
    #
    # 这里将应当通过的情况与上面两种应当拒绝的情况一起验证，从正反两面确定规则。
    # 如果只测试应当拒绝的情况，一概拒绝所有声明的检查也能通过测试。
    """Both defects have a fix that keeps the prose: drop the union, lift the comment.

    Asserted together with the two rejections above so the rule is pinned from both sides -
    a check that only ever rejects would also pass if it rejected everything.
    """
    py = _paired_notebook(
        tmp_path,
        '# %% tags=["parameters"]\n'
        "# None defers to the configured count; an int caps it.\n"
        "TOP_N_COMBOS = None\n"
        "# 0 = the smallest feasible k\n"
        "TOP_K = 0\n"
        "\n# %%\nprint(TOP_N_COMBOS, TOP_K)\n",
    )

    assert unusable_parameters(py, ["TOP_N_COMBOS", "TOP_K"]) == {}


def test_unusable_parameters_asks_nothing_of_papermill_without_a_paired_notebook(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 没有 `.ipynb` 文件就无法让 papermill 判断声明是否可见，因此此处不作判定。
    #
    # 本文件中的其他测试都只写 `.py` 文件。如果把这些声明报告为不可见，
    # 检查就会因为缺少文件而触发，与声明本身无关，
    # 结果是整个测试套件都会失败，而非仅指出真正存在缺陷的笔记本。
    """No `.ipynb` means the question cannot be put to papermill, so it is not answered.

    Every other test in this file writes the `.py` alone. Reporting those as invisible
    would make the check fire on the absence of a file rather than on the declaration, and
    would fail this suite wholesale rather than the notebooks the defect is in.
    """
    py = _notebook(
        tmp_path,
        _VISIBILITY_BODY.format(decl="TOP_N_COMBOS: int | None = None", name="TOP_N_COMBOS"),
    )

    assert unusable_parameters(py, ["TOP_N_COMBOS"]) == {}


def test_unusable_parameters_accepts_a_name_bound_in_the_parameters_cell(tmp_path: Path) -> None:
    py = _notebook(
        tmp_path,
        '# %%\nimport os\n\n# %% tags=["parameters"]\nN_EPOCHS = 100\n\n# %%\nprint(N_EPOCHS)\n',
    )

    assert unusable_parameters(py, ["N_EPOCHS"]) == {}


def test_unusable_parameters_accepts_a_name_the_notebook_assigns_above_that_cell(
    tmp_path: Path,
) -> None:
    # 中文说明
    # Papermill 在带标签的单元格之后注入参数，因此可以覆盖该单元格之前的赋值。
    # `case_studies/us_equities_panel/02_labels` 在配置块中设置 `START_DATE`，
    # 并在该单元格之后读取它，因此覆盖值能够生效。
    """Papermill injects after the tagged cell, so it overrides an assignment made
    above one. `case_studies/us_equities_panel/02_labels` sets `START_DATE` in its
    configuration block and reads it below the cell; the override works."""
    py = _notebook(
        tmp_path,
        '# %%\nSTART_DATE = "1990-01-01"\n\n# %% tags=["parameters"]\nSEED = 42\n\n'
        "# %%\nload(start_date=START_DATE)\n",
    )

    assert unusable_parameters(py, ["START_DATE"]) == {}


def test_unusable_parameters_rejects_a_name_the_notebook_never_reads(tmp_path: Path) -> None:
    # 中文说明
    # `12_gradient_boosting/07_hpo_comparison` 在参数单元格中声明了 `N_OPTUNA_TRIALS`，
    # 此后却再也没有引用它，因此测试中声明的规模缩减
    # 一次也没有生效。
    """`12_gradient_boosting/07_hpo_comparison` declares `N_OPTUNA_TRIALS` in its
    parameters cell and never mentions it again, so the reduction the test states
    has never once applied."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nN_OPTUNA_TRIALS = 50\nSEED = 42\n\n# %%\nprint(SEED)\n',
    )

    assert "never reads it" in unusable_parameters(py, ["N_OPTUNA_TRIALS"])["N_OPTUNA_TRIALS"]


def test_unusable_parameters_rejects_a_name_bound_only_below_the_parameters_cell(
    tmp_path: Path,
) -> None:
    # 中文说明
    # Papermill 注入的单元格紧跟在带标签的单元格之后，因此后面的绑定会覆盖注入值，
    # 效果与从未使用过这个值完全相同，而且同样没有任何提示。
    """Papermill's injected cell goes directly after the tagged cell, so a binding
    further down overwrites it — the same silent no-op as never using it at all."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nSEED = 42\n\n# %%\nMAX_SYMBOLS = 0\nprint(MAX_SYMBOLS)\n',
    )

    assert "MAX_SYMBOLS" in unusable_parameters(py, ["MAX_SYMBOLS"])


def test_unusable_parameters_allows_a_rebind_that_reads_the_injected_value_first(
    tmp_path: Path,
) -> None:
    # 中文说明
    # `12_causal_dml` 笔记本应用覆盖值时，先把注入值写入配置字典，
    # 然后将它读回到同名变量中。重新绑定后仍保留了注入值，
    # 因此该条目有效，全面检查时不能将它剔除。
    """How the `12_causal_dml` notebooks apply an override: push the injected
    value into the config dict, then read it back under the same name. The value
    survives the rebind, so the entry is valid and must not be swept away."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nCV_FOLDS = 5\n\n# %%\n'
        'cfg["n_folds"] = CV_FOLDS\nCV_FOLDS = cfg.get("n_folds", 5)\n',
    )

    assert unusable_parameters(py, ["CV_FOLDS"]) == {}


def test_unusable_parameters_asks_only_that_one_read_get_the_injected_value(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 只要求注入值能传到使用它的代码处，无须一直保留到最后。
    # 在这里，第 5 行读到了该值。后续绑定会改变再读取时得到的值，
    # 但此后并没有读取操作。
    """The contract is that the value reaches code that uses it, not that it
    survives to the end. Here it reaches line 5; the binding below changes what a
    later read would see, and there is no later read."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nCV_FOLDS = 5\n\n# %%\n'
        'cfg["n_folds"] = CV_FOLDS\nCV_FOLDS = cfg.get("n_folds", 5)\n\n# %%\nCV_FOLDS = 10\n',
    )

    assert unusable_parameters(py, ["CV_FOLDS"]) == {}


def test_unusable_parameters_rejects_a_branch_local_overwrite(tmp_path: Path) -> None:
    # 中文说明
    # `07_defining_the_learning_task/07_multiple_testing` 曾在 `if min_len > 1:` 分支内执行 `n_rad_etf =
    # N_RAD_ETF`，随后仅在同一分支的下一行读取该变量，
    # 其他地方都没有读取它。因此代码不可能读到注入值，覆盖配置虽然写着
    # 运行 500 次模拟，实际却从未按这个设置运行。
    """`07_defining_the_learning_task/07_multiple_testing` had this: `n_rad_etf =
    N_RAD_ETF` inside `if min_len > 1:`, read on the next line inside the same
    branch and nowhere else. The injected value can never be the one read, so the
    override sat there stating a 500-simulation run that never happened."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nn_rad_etf = 500\nN_RAD_ETF = 5000\n\n# %%\n'
        "if min_len > 1:\n    n_rad_etf = N_RAD_ETF\n    run(n_simulations=n_rad_etf)\n",
    )

    assert "rebinds the name first" in unusable_parameters(py, ["n_rad_etf"])["n_rad_etf"]


def test_unusable_parameters_allows_a_rebind_on_a_branch_that_does_not_read_it(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 按设计，这种情况应当通过检查。笔记本在读取参数的那条路径上能获得注入值，
    # 这正是本函数要判断的事情。至于某一次运行会走哪条路径，
    # 则由笔记本本身决定。
    """Accepted by design. The parameter reaches the notebook on the path that
    reads it, which is what this function decides; which path a given run takes
    is a question about the notebook."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "if MAX_SYMBOLS:\n    universe = pick(MAX_SYMBOLS)\nelse:\n    MAX_SYMBOLS = 500\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_rejects_a_rebind_that_reads_nothing_first(tmp_path: Path) -> None:
    # 中文说明
    # 十个案例研究笔记本都曾有这种情况：参数在参数单元格中声明，
    # 几行之后就被覆盖，其间没有代码读取过注入值。
    """The shape ten case study notebooks had: declared in the parameters cell,
    then overwritten a few lines below without the injected value being read."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nSTART_DATE = "2006-01-01"\n\n# %%\n'
        'START_DATE = "2006-01-01"\nprint(START_DATE)\n',
    )

    assert "overwrites the injected value" in unusable_parameters(py, ["START_DATE"])["START_DATE"]


def test_unusable_parameters_allows_a_conditional_derivation(tmp_path: Path) -> None:
    # 中文说明
    # 如果笔记本读取注入值，并在满足某个条件时据此推导新值，
    # 就已经实际使用了该参数，并没有丢弃它。如果把这种用法标成问题，
    # 就会迫使作者转而采用允许列表。
    """A notebook that reads the injected value and derives from it under a guard
    is using the parameter, not discarding it. Flagging this would push authors
    toward an allowlist."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "if MAX_SYMBOLS == 0:\n    MAX_SYMBOLS = len(universe)\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_leaves_a_binding_nested_in_control_flow_alone(
    tmp_path: Path,
) -> None:
    # 中文说明
    # `if`/`for`/`try` 中的绑定不一定会执行，要判断它是否执行，
    # 需要做分支分析，这超出了本文件的职责。`25_live_trading`
    # 在检测到 papermill 时会强制设置 `LIVE_FEED = 0`，
    # 而其他所有路径仍能获得覆盖值。
    """A binding under `if`/`for`/`try` may not run, and deciding whether it does
    needs branch analysis this file has no business carrying. `25_live_trading`
    forces `LIVE_FEED = 0` under a papermill-detection guard; the override still
    reaches every other path."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nLIVE_FEED = 1\n\n# %%\n'
        'if os.environ.get("HEADLESS"):\n    LIVE_FEED = 0\n\n# %%\nprint(LIVE_FEED)\n',
    )

    assert unusable_parameters(py, ["LIVE_FEED"]) == {}


def test_unusable_parameters_reads_both_branch_orders_the_same_way(tmp_path: Path) -> None:
    # 中文说明
    # 交换两个分支的顺序不能改变判定结果。两种顺序下都各有一条路径能读取注入的参数，
    # 因此两者都应通过检查。
    """Swapping the branches must not swap the verdict. Both orders reach the
    parameter on one path, so both are accepted."""
    read_first = _notebook(
        tmp_path / "a",
        '# %% tags=["parameters"]\nX = 0\n\n# %%\nif cond:\n    use(X)\nelse:\n    X = 1\n',
    )
    bind_first = _notebook(
        tmp_path / "b",
        '# %% tags=["parameters"]\nX = 0\n\n# %%\nif cond:\n    X = 1\nelse:\n    use(X)\n',
    )

    assert unusable_parameters(read_first, ["X"]) == unusable_parameters(bind_first, ["X"]) == {}


def test_unusable_parameters_leaves_a_name_a_function_reads_alone(tmp_path: Path) -> None:
    # 中文说明
    # 读取参数的函数可能在后面的绑定执行之前就被调用，
    # 因此不能断定注入值已被覆盖。分析无法确定时就不报告问题。
    # 漏检一个无效条目只会多留一行过时配置，而误拒一个条目
    # 却会使一项确实有效的缩减设置失效。
    """A function that reads the parameter may be called before the binding below
    it, so an overwrite cannot be established. Where the analysis cannot be sure
    it says nothing: a missed dead entry costs a stale line, a wrong rejection
    costs a real reduction."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "def report():\n    return MAX_SYMBOLS\n\nreport()\nMAX_SYMBOLS = 500\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_does_not_take_a_function_local_for_a_read(tmp_path: Path) -> None:
    # 中文说明
    # 根据 Python 的作用域规则，只要函数体内也绑定了某个名称，它在整个函数体内就是局部名称，
    # 因此在函数体内读取它，并不能说明模块级变量被读取过。
    """A name the body also binds is local to it throughout, by Python's scoping
    rule, so reading it there says nothing about the module-level variable."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "def report():\n    MAX_SYMBOLS = 1\n    return MAX_SYMBOLS\n",
    )

    assert "never reads it" in unusable_parameters(py, ["MAX_SYMBOLS"])["MAX_SYMBOLS"]


def test_unusable_parameters_ignores_a_committed_injected_parameters_cell(tmp_path: Path) -> None:
    # 中文说明
    # Papermill 会将这样的单元格写入它执行的每个笔记本，并在下次运行时替换它。
    # 如果把它当作笔记本自身的代码，就会误报笔记本覆盖了
    # papermill 即将注入的值。`case_studies/etfs/11a_pca` 和
    # `11b_ipca` 各自曾提交过一个这样的单元格，它们是仓库中最后两个这样的实例。
    # 后来迁移时重写了参数单元格，但辅助函数遇到注入单元格时仍须忽略它。
    """Papermill writes such a cell into any notebook it executes, and the next run
    replaces it, so reading it as notebook code would report the notebook overwriting
    exactly what papermill is about to inject. `case_studies/etfs/11a_pca` and
    `11b_ipca` carried one committed each - the last two in the repo - until their
    migrations rewrote the parameters cell; the helper still has to ignore one."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nUSE_CACHE = True\n\n'
        '# %% papermill={"duration": 0.1} tags=["injected-parameters"]\n'
        "# Parameters\nUSE_CACHE = False\n\n# %%\nprint(USE_CACHE)\n",
    )

    assert unusable_parameters(py, ["USE_CACHE"]) == {}


def test_unusable_parameters_does_not_take_a_comprehension_target_for_a_rebind(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 推导式有自己的作用域，因此它的循环变量不会在模块中绑定任何名称。
    # 如果把它视为重新绑定，就会把有效条目误判为失败。
    """A comprehension has its own scope, so its loop variable binds nothing in
    the module. Reading it as a rebinding would redden a valid entry."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nSYMBOLS = ["AAPL"]\n\n# %%\n'
        "picked = [SYMBOLS for SYMBOLS in universe]\nprint(SYMBOLS, picked)\n",
    )

    assert unusable_parameters(py, ["SYMBOLS"]) == {}


def test_unusable_parameters_accepts_a_name_that_reaches_by_preview_translation(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 使用 PREVIEW_REDUCTIONS 的笔记本从不直接引用 MAX_FOLDS，测试框架会将其并入映射。
    #
    # `research_preview_parameters` 会取出 `PREVIEW_TRANSLATED_PARAMETERS` 中各名称对应的值，移入
    # PREVIEW_REDUCTIONS 映射，因此笔记本读取的是缩减设置，无须引用覆盖配置中的原名。
    # 在 agent/us-equities-panel-notebooks 上实测时，检查报告 `06_linear` 和 `07_gbm`
    # 无法接收 MAX_FOLDS 和 MAX_SYMBOLS，但这两个参数实际上都能传到这两个笔记本。
    """A PREVIEW_REDUCTIONS notebook never names MAX_FOLDS; the harness folds it in.

    `research_preview_parameters` pops the names in `PREVIEW_TRANSLATED_PARAMETERS` into the
    PREVIEW_REDUCTIONS mapping, so the notebook reads the reduction and not the override name.
    Measured on agent/us-equities-panel-notebooks: `06_linear` and `07_gbm` were reported
    unreachable on MAX_FOLDS and MAX_SYMBOLS, both of which do reach them.
    """
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nPREVIEW_REDUCTIONS = {}\n\n# %%\nprint(PREVIEW_REDUCTIONS)\n',
    )
    assert unusable_parameters(py, sorted(PREVIEW_TRANSLATED_PARAMETERS)) == {}


def test_unusable_parameters_still_rejects_an_untranslated_name_on_such_a_notebook(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 只有经过转换的名称才享有豁免，笔记本中的其他名称仍需接受检查。
    """The exemption covers the translated names only, not every name on the notebook."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nPREVIEW_REDUCTIONS = {}\n\n# %%\nprint(PREVIEW_REDUCTIONS)\n',
    )
    assert "never reads it" in unusable_parameters(py, ["TOP_N_COMBOS"])["TOP_N_COMBOS"]


def test_unusable_parameters_does_not_exempt_a_translated_name_without_the_mapping(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 未声明 PREVIEW_REDUCTIONS 就不会进行转换，因此笔记本必须读取 MAX_SYMBOLS。
    """No PREVIEW_REDUCTIONS declared means no translation, so MAX_SYMBOLS must be read."""
    py = _notebook(tmp_path, '# %% tags=["parameters"]\nLABELS = []\n\n# %%\nprint(LABELS)\n')
    assert "never reads it" in unusable_parameters(py, ["MAX_SYMBOLS"])["MAX_SYMBOLS"]


def test_unusable_parameters_rejects_a_notebook_with_no_parameters_cell(tmp_path: Path) -> None:
    # 中文说明
    # 如果没有带标签的单元格，papermill 会在导入语句之前注入参数，因此笔记本自身的每次绑定都会优先生效。
    # 曾有三个案例研究笔记本处于这种状态。
    """Without a tagged cell papermill injects above the imports, so every binding
    the notebook makes wins. Three case study notebooks were in this state."""
    py = _notebook(tmp_path, "# %%\nMAX_FOLDS = 0\nprint(MAX_FOLDS)\n")

    assert "top of the notebook" in unusable_parameters(py, ["MAX_FOLDS"])["MAX_FOLDS"]


def test_unusable_parameters_rejects_a_notebook_that_does_not_exist(tmp_path: Path) -> None:
    problems = unusable_parameters(tmp_path / "gone.py", ["MAX_SYMBOLS"])

    assert "no notebook" in problems["MAX_SYMBOLS"]


def test_unusable_parameters_is_silent_on_an_entry_with_no_parameters(tmp_path: Path) -> None:
    assert unusable_parameters(tmp_path / "gone.py", []) == {}


def test_overrides_shares_no_config_block_between_notebooks() -> None:
    # 中文说明
    # 使用 YAML 锚点时，修改一个笔记本的配置条目会影响所有通过别名引用它的笔记本。
    # 文件中原有三个由 `yaml.dump` 生成的锚点，名称为
    # `id001`-`id003`，覆盖七个案例研究中的 18 个条目。
    # 因此，修正其中一个条目的 `TOP_N_PREDICTIONS` 时，还会在没有任何提示的情况下
    # 一并改动其他六个条目，尽管它们读取的是另一组参数。
    """A YAML anchor makes an edit to one notebook's entry land on every notebook
    that aliases it. The three the file carried were `yaml.dump` artifacts named
    `id001`-`id003`, and they covered 18 case study entries across seven case
    studies, so correcting `TOP_N_PREDICTIONS` for one silently corrected six
    others that read a different set of parameters.
    """
    text = (REPO_ROOT / "tests" / "overrides.yaml").read_text()

    assert re.search(r"^\S.*:\s*[&*]\w+\s*$", text, re.MULTILINE) is None


def test_unusable_parameters_rejects_a_name_an_import_below_the_cell_rebinds(
    tmp_path: Path,
) -> None:
    # 中文说明
    # `from config import MAX_SYMBOLS` 会像赋值语句一样丢弃注入值，
    # 后续代码读取的是导入的值。
    """`from config import MAX_SYMBOLS` discards the injected value exactly as an
    assignment would, and the read below it reads the imported one."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "from config import MAX_SYMBOLS\n\nprint(MAX_SYMBOLS)\n",
    )

    assert (
        "overwrites the injected value" in unusable_parameters(py, ["MAX_SYMBOLS"])["MAX_SYMBOLS"]
    )


def test_unusable_parameters_does_not_take_a_comprehension_local_for_a_read(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 在 `[SYMBOLS for SYMBOLS in universe]` 中，SYMBOLS 属于推导式自身的作用域，
    # 因此它会遮蔽模块变量，表达式并未读取该模块变量。
    """Inside `[SYMBOLS for SYMBOLS in universe]` the name is the comprehension's
    own, so it shadows the module variable rather than reading it."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nSYMBOLS = ["AAPL"]\n\n# %%\n'
        "picked = [SYMBOLS for SYMBOLS in universe]\nprint(picked)\n",
    )

    assert "never reads it" in unusable_parameters(py, ["SYMBOLS"])["SYMBOLS"]


def test_unusable_parameters_treats_a_class_body_as_running_where_it_is_written(
    tmp_path: Path,
) -> None:
    # 中文说明
    # Python 执行到 `class` 语句时就会执行类体，不会等到创建实例时才执行。
    # 因此，如果某个值在类定义之前就已被覆盖，类体中的读取操作
    # 也无法保住这个值。
    """Python executes a class body at the `class` statement, not when something
    instantiates it, so a read there cannot protect a value already overwritten
    above it."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\nMAX_SYMBOLS = 500\n\n'
        "class Universe:\n    size = MAX_SYMBOLS\n",
    )

    assert (
        "overwrites the injected value" in unusable_parameters(py, ["MAX_SYMBOLS"])["MAX_SYMBOLS"]
    )


def test_unusable_parameters_counts_a_class_body_read_as_a_read(tmp_path: Path) -> None:
    # 中文说明
    # 同一规则还有另一面：如果类体读取了参数，
    # 就确实在模块级执行过程中使用了该参数。
    """The other half of the same rule: a class body reading the parameter is a
    real use of it, at module level."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\nclass Universe:\n    size = MAX_SYMBOLS\n',
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_does_not_let_a_nested_local_hide_an_outer_read(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 内层函数给 `MAX_SYMBOLS` 赋值，外层函数则读取这个名称。
    # 如果合并收集两个作用域中的局部名称，就会把外层读取的名称也当作局部变量，
    # 从而拒绝笔记本实际用到的覆盖值。
    """`MAX_SYMBOLS` is assigned in the inner function and read in the outer one.
    Collecting locals across both scopes would call the outer read local too, and
    reject an override the notebook does use."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "def outer():\n"
        "    def inner():\n"
        "        MAX_SYMBOLS = 1\n"
        "        return MAX_SYMBOLS\n"
        "    return inner(), MAX_SYMBOLS\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_counts_a_comprehension_inside_a_function(tmp_path: Path) -> None:
    # 中文说明
    # 推导式有自己的作用域，但它的自由变量会向外层作用域查找，
    # 因此在推导式中读取参数确实算使用了它。漏掉这种情况，
    # 就会删去有效的缩减设置。
    """A comprehension has its own scope, but its free variables resolve outward,
    so reading the parameter there is a real use of it. Missing this would delete
    a working reduction."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "def pick(universe):\n    return [s for s in universe[:MAX_SYMBOLS]]\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_does_not_treat_a_try_body_as_certain(tmp_path: Path) -> None:
    # 中文说明
    # 绑定之前的代码可能抛出异常，此时执行异常处理程序时，
    # 注入值仍然有效。绑定发生在 `try` 块中，而读取发生在异常处理程序中，
    # 因此这两项操作位于不同的执行路径上。
    """Something above the binding can raise, in which case the handler runs with
    the injected value still in place. The binding is in the `try` body and the
    read is in the handler, so neither is on the other's path."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "try:\n    fetch()\n    MAX_SYMBOLS = 500\nexcept RuntimeError:\n"
        "    fallback(MAX_SYMBOLS)\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_orders_a_multiline_self_rebinding_correctly(tmp_path: Path) -> None:
    # 中文说明
    # `ast` 将 `X = (\n    X + 1\n)` 的赋值目标放在较早的行上，
    # 因此如果按行号排序，就会把它误判为覆盖。实际上会先对右侧表达式求值，
    # 事件序列记录的正是这个顺序。
    """`ast` puts the target of `X = (\\n    X + 1\\n)` on the earlier line, so
    ordering by line number would read this as an overwrite. The right-hand side
    is evaluated first, which is what the event sequence records."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "MAX_SYMBOLS = (\n    MAX_SYMBOLS + 1\n)\nprint(MAX_SYMBOLS)\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_sees_a_class_body_nested_in_a_function(tmp_path: Path) -> None:
    # 中文说明
    # 模块级类的类体在执行到定义处时运行，而函数内部的类体要等到
    # 该函数被调用时才运行。因此，类体中的读取发生得较晚，
    # 漏掉这些读取就会拒绝笔记本实际用到的参数。
    """A class at module level runs where it is written, but one inside a
    function runs when that function is called. Its reads are deferred, and
    missing them would reject a parameter the notebook does use."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "def build():\n    class Config:\n        limit = MAX_SYMBOLS\n\n    return Config\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_keeps_a_nested_class_attribute_class_local(tmp_path: Path) -> None:
    # 中文说明
    # 类体先给这个名称赋值，随后才读取它，因此读取时解析到的是类属性，
    # 这不能说明参数被读取过。
    """The name is assigned in the class body before it is read there, so the
    read resolves to the class attribute and says nothing about the parameter."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "def build():\n    class Config:\n        MAX_SYMBOLS = 10\n"
        "        limit = MAX_SYMBOLS\n\n    return Config\n",
    )

    assert "never reads it" in unusable_parameters(py, ["MAX_SYMBOLS"])["MAX_SYMBOLS"]


def test_unusable_parameters_ignores_a_bare_annotation(tmp_path: Path) -> None:
    # 中文说明
    # `MAX_SYMBOLS: int` 只做类型注解，没有赋值。它不会绑定任何值，
    # 因此后续代码读到的仍是注入值。
    """`MAX_SYMBOLS: int` annotates without assigning. It binds nothing, so the
    injected value is still what the read below it sees."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\nMAX_SYMBOLS: int\nprint(MAX_SYMBOLS)\n',
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_orders_a_walrus_value_before_its_target(tmp_path: Path) -> None:
    # 中文说明
    # `(X := max(1, X))` 先读取 X 来计算新值，Python 随后才将 X 绑定到该值。AST
    # 把赋值目标列在前面，因此如果按子节点的排列顺序遍历，
    # 就会把它误判为覆盖。
    """`(X := max(1, X))` reads X to compute the value Python then binds. The AST
    lists the target first, so walking children in order would call it an
    overwrite."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMAX_SYMBOLS = 0\n\n# %%\n'
        "print(MAX_SYMBOLS := max(1, MAX_SYMBOLS))\n",
    )

    assert unusable_parameters(py, ["MAX_SYMBOLS"]) == {}


def test_unusable_parameters_rejects_a_rebind_no_call_can_precede(tmp_path: Path) -> None:
    # 中文说明
    # `case_studies/sp500_equity_option_analytics/04_model_based_features` 曾有这种情况：
    # 参数单元格设置了 MIN_OBS，单元格下方又重复赋了同一个值，
    # 而且只有函数会读取它。遇到函数读取参数时，检查通常会保留该参数，
    # 但从参数单元格到重新绑定之间，没有任何代码能调用这些函数，
    # 因此它们都不可能读到注入值。
    """`case_studies/sp500_equity_option_analytics/04_model_based_features` had
    this: the parameters cell sets MIN_OBS, a duplicate assignment repeats it
    below the cell, and only functions read it. A function read normally earns
    the benefit of the doubt, but nothing between the cell and the rebinding can
    call one, so the injected value cannot reach any of them."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\nMIN_OBS = 252\n\n# %%\n'
        "def fit(x):\n    return len(x) >= MIN_OBS\n",
    )

    assert "before anything below" in unusable_parameters(py, ["MIN_OBS"])["MIN_OBS"]


def test_unusable_parameters_keeps_a_rebind_a_local_call_precedes(tmp_path: Path) -> None:
    # 中文说明
    # 代码结构相同，但笔记本在重新绑定前调用了自己定义的函数，
    # 因此这次调用读到了注入值，覆盖设置确实生效了。
    """Same shape, but the notebook calls its own function before the rebinding,
    so that call reads the injected value and the override did land."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\n'
        "def fit(x):\n    return len(x) >= MIN_OBS\n\n# %%\n"
        "first = fit(sample)\nMIN_OBS = 252\n",
    )

    assert unusable_parameters(py, ["MIN_OBS"]) == {}


def test_unusable_parameters_ignores_an_imported_call_before_a_rebind(tmp_path: Path) -> None:
    # 中文说明
    # 导入的辅助函数无法读取本笔记本的参数，因此调用它不会触发
    # 延迟读取。如果把这次调用也算进去，上面的 sp500 案例
    # 就会通过检查。
    """An imported helper cannot read this notebook's parameter, so a call to one
    is not what lets a deferred read happen. Counting it would have let the
    sp500 case above pass."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\n'
        'CASE_DIR = get_case_study_dir("x")\nMIN_OBS = 252\n\n# %%\n'
        "def fit(x):\n    return len(x) >= MIN_OBS\n",
    )

    assert "before anything below" in unusable_parameters(py, ["MIN_OBS"])["MIN_OBS"]


def test_unusable_parameters_ignores_a_call_that_cannot_read_the_name(tmp_path: Path) -> None:
    # 中文说明
    # 重新绑定前调用的辅助函数从未使用 MIN_OBS，
    # 因此这次调用不能证明有代码读取了注入值。如果把任意本地函数调用都算进去，
    # 这项失效的覆盖设置就会通过检查。
    """The call before the rebinding is to a helper that never touches MIN_OBS,
    so it is not evidence that the injected value was read. Counting any local
    call would let this stale override through."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\n'
        "def describe(x):\n    return len(x)\n\n"
        "def fit(x):\n    return len(x) >= MIN_OBS\n\n# %%\n"
        "n = describe(sample)\nMIN_OBS = 252\n\n# %%\nresult = fit(sample)\n",
    )

    assert "before anything below" in unusable_parameters(py, ["MIN_OBS"])["MIN_OBS"]


def test_unusable_parameters_follows_a_call_through_a_local_helper(tmp_path: Path) -> None:
    # 中文说明
    # `run` 没有直接引用 MIN_OBS，但它调用的 `fit` 引用了该参数。因此，在重新绑定前
    # 调用 `run` 确实会读到注入值。
    """`run` does not name MIN_OBS, but it calls `fit`, which does. Calling `run`
    before the rebinding therefore does read the injected value."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\n'
        "def fit(x):\n    return len(x) >= MIN_OBS\n\n"
        "def run(x):\n    return fit(x)\n\n# %%\n"
        "first = run(sample)\nMIN_OBS = 252\n",
    )

    assert unusable_parameters(py, ["MIN_OBS"]) == {}


def test_unusable_parameters_keeps_the_exemption_for_a_lambda_read(tmp_path: Path) -> None:
    # 中文说明
    # lambda 表达式本身没有可供调用点引用的名称，因此无法确定哪次调用会触发读取。
    # 在这种无法判定的情况下，检查仍保留该参数。
    """A lambda is not a name a call site can use, so which call triggers its read
    cannot be established. The parameter keeps the benefit of the doubt."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\n'
        "check = lambda x: len(x) >= MIN_OBS\nMIN_OBS = 252\n",
    )

    assert unusable_parameters(py, ["MIN_OBS"]) == {}


def test_unusable_parameters_orders_a_call_in_a_multiline_assignment(tmp_path: Path) -> None:
    # 中文说明
    # 读取 MIN_OBS 的调用出现在赋值目标所在行之后，
    # 但 Python 会先对这个调用求值，再把结果赋给目标。按行号排序会把
    # 重新绑定排在调用之前，导致检查拒绝一个实际已被读取的参数。
    """The call that reads MIN_OBS is on a later line than the assignment target
    it feeds, but Python evaluates it first. Ordering by line would place the
    rebinding ahead of the call and reject a parameter that is read."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nMIN_OBS = 252\n\n# %%\n'
        "def fit(x):\n    return len(x) >= MIN_OBS\n\n# %%\n"
        "MIN_OBS = (\n    252 if fit(sample) else 0\n)\n",
    )

    assert unusable_parameters(py, ["MIN_OBS"]) == {}


def test_unusable_parameters_treats_a_class_attribute_as_shadowing(tmp_path: Path) -> None:
    # 中文说明
    # 类体在自己的命名空间中赋值，因此随后在类体中读取该名称时，
    # 读到的是类属性。如果将其算作对参数的读取，检查就会接受
    # 笔记本无法使用的覆盖设置。
    """A class body assigns into its own namespace, so the read after it resolves
    to the attribute. Counting it as a read of the parameter would accept an
    override the notebook cannot use."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nLIMIT = 0\n\n# %%\n'
        "class Config:\n    LIMIT = 500\n    size = LIMIT\n",
    )

    assert "never reads it" in unusable_parameters(py, ["LIMIT"])["LIMIT"]


def test_unusable_parameters_keeps_a_class_read_before_its_attribute(tmp_path: Path) -> None:
    # 中文说明
    # 先读取，再赋值：读取时仍会向外层作用域查找该名称并读到参数，
    # 因此覆盖设置生效。
    """Read first, assign second: the read still resolves outward to the
    parameter, so the override lands."""
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nLIMIT = 0\n\n# %%\n'
        "class Config:\n    size = LIMIT\n    LIMIT = 500\n",
    )

    assert unusable_parameters(py, ["LIMIT"]) == {}


class _FakePapermill(types.ModuleType):
    # 中文说明
    # 用作 papermill 的替身，因为 `test-unit` 特意不安装 papermill。
    #
    # 两条执行路径都在函数内部执行 `import papermill as pm`，因此导入的都是
    # 放在 sys.modules 中的模块。此时记录的 os.environ
    # 正是内核会继承的环境。
    """Stands in for papermill, which `test-unit` deliberately does not install.

    Both execution paths do `import papermill as pm` inside the function, so a module
    placed in sys.modules is what they get. Recording os.environ at that moment is
    exactly what the kernel would inherit.
    """

    class PapermillExecutionError(Exception):
        cell_index = 0
        ename = "x"
        evalue = "x"

    def __init__(self, seen: dict[str, str | None]) -> None:
        super().__init__("papermill")
        self.seen = seen

    def execute_notebook(self, *args, **kwargs) -> None:
        for name in pm_helpers.KERNEL_THREAD_CAPS:
            self.seen[name] = os.environ.get(name)


def _fake_papermill(monkeypatch) -> dict[str, str | None]:
    seen: dict[str, str | None] = {}
    monkeypatch.setitem(sys.modules, "papermill", _FakePapermill(seen))
    for name in pm_helpers.KERNEL_THREAD_CAPS:
        monkeypatch.setenv(name, "24")
    return seen


def test_run_notebook_caps_the_kernel_thread_pools(tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 在 papermill 启动内核之前，先固定内核可能创建的每个线程池的线程数上限。
    #
    # 如果不设上限，scikit-learn、BLAS 和 numexpr 各自都会为每个核心创建一个线程，
    # 多个测试套件又会同时运行，而 OpenMP 线程池在等待时会自旋，
    # 不会阻塞。由此增加的实际耗时会计入当时正在执行的单元格，
    # 仅凭日志看不出究竟是这些开销，还是单元格本身运行缓慢。
    """Every pool the kernel can open is pinned before papermill starts it.

    Unpinned, each of scikit-learn, the BLAS and numexpr opens one thread per
    core, several suites run at once, and the OpenMP pools spin rather than block
    while they wait. The wall-clock cost lands inside whichever cell is running
    and is indistinguishable in the log from that cell being slow.
    """
    py = tmp_path / "01_demo.py"
    py.write_text('# %% tags=["parameters"]\nX = 1\n', encoding="utf-8")
    monkeypatch.setattr(pm_helpers, "sync_notebook", lambda p: py.with_suffix(".ipynb"))
    seen = _fake_papermill(monkeypatch)

    pm_helpers.run_notebook(py_path=py, timeout=5)

    assert seen == dict.fromkeys(pm_helpers.KERNEL_THREAD_CAPS, pm_helpers.KERNEL_THREAD_CAP)
    # ……随后恢复原值，以免这些上限继续影响 pytest 进程。
    assert os.environ["OMP_NUM_THREADS"] == "24"


def test_reduced_harness_injects_only_migrated_study_preview_parameters(
    tmp_path: Path,
) -> None:
    migrated = tmp_path / "06_model.py"
    migrated.write_text(
        '# %% tags=["parameters"]\n'
        'EXECUTION_TIER = "canonical"\n'
        'WORKSPACE = "experiments/unrelated"\n'
        "MAX_FOLDS = 8\n"
        "# %%\n"
        "print(EXECUTION_TIER, WORKSPACE, MAX_FOLDS)\n",
        encoding="utf-8",
    )
    legacy = tmp_path / "05_legacy.py"
    legacy.write_text(
        '# %% tags=["parameters"]\nMAX_FOLDS = 8\n# %%\nprint(MAX_FOLDS)\n',
        encoding="utf-8",
    )
    isolated = tmp_path / "isolated"

    migrated_parameters = research_preview_parameters(
        migrated,
        {"MAX_FOLDS": 1, "WORKSPACE": "experiments/unrelated"},
        isolated,
    )
    legacy_parameters = research_preview_parameters(legacy, {"MAX_FOLDS": 1}, isolated)

    assert migrated_parameters == {
        "EXECUTION_TIER": "preview",
        "MAX_FOLDS": 1,
        "WORKSPACE": str(isolated.resolve()),
    }
    assert legacy_parameters == {"MAX_FOLDS": 1}


def test_run_notebook_requires_explicit_research_preview_opt_in(
    tmp_path: Path, monkeypatch
) -> None:
    py = tmp_path / "06_model.py"
    py.write_text(
        '# %% tags=["parameters"]\nEXECUTION_TIER = "canonical"\nWORKSPACE = None\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(pm_helpers, "sync_notebook", lambda path: path.with_suffix(".ipynb"))
    _fake_papermill(monkeypatch)
    calls: list[Path] = []

    def inject(py_path: Path, parameters: dict | None, output_dir: Path | None) -> dict:
        calls.append(py_path)
        return dict(parameters or {})

    monkeypatch.setattr(pm_helpers, "research_preview_parameters", inject)

    pm_helpers.run_notebook(py, output_dir=tmp_path / "canonical")
    assert calls == []

    pm_helpers.run_notebook(
        py,
        output_dir=tmp_path / "preview",
        research_preview=True,
    )
    assert calls == [py]


def test_notebook_worker_caps_the_same_pools(tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 完整执行路径自行构建环境变量表，因此可能与 run_notebook 使用的表产生偏差。
    # 两者都从同一张表读取设置，一旦不再如此，本测试就能发现。
    """The full-execution path builds its own env table, so it can drift from
    run_notebook's. Both read one table, and this is what notices if they stop."""
    from tests import notebook_worker

    py = tmp_path / "01_demo.py"
    py.write_text('# %% tags=["parameters"]\nX = 1\n', encoding="utf-8")
    py.with_suffix(".ipynb").write_text("{}", encoding="utf-8")
    seen = _fake_papermill(monkeypatch)

    notebook_worker._run_full_notebook(
        py_path=py,
        timeout=5,
        output_dir=None,
        data_dir=None,
        extra_env={},
        sync_policy="never",
    )

    assert seen == dict.fromkeys(pm_helpers.KERNEL_THREAD_CAPS, pm_helpers.KERNEL_THREAD_CAP)


def test_injected_parameters_drops_preview_reductions_on_a_canonical_run() -> None:
    # 中文说明
    # 标准运行不得携带仅供预览使用的参数。
    #
    # ``tests/generate_intermediates.py`` 在 ``research_preview=False`` 时读取相同的覆盖配置项。
    # DML 请求构建器会拒绝声明了规模缩减设置的标准请求，
    # 因此在这里注入这些设置会导致请求在构建阶段失败。
    """A canonical run must not carry a preview-only parameter.

    ``tests/generate_intermediates.py`` reads the same override entries with
    ``research_preview=False``. The DML request builder rejects a canonical request that
    declares reductions, so injecting them there fails at request construction.
    """
    declared = {"PREVIEW_REDUCTIONS": {"max_samples": 5000}, "MAX_SYMBOLS": 5}
    resolved = injected_parameters(
        Path("case_studies/cme_futures/11_causal_dml.py"),
        declared,
        None,
        research_preview=False,
    )
    assert resolved == {"MAX_SYMBOLS": 5}
    assert declared["PREVIEW_REDUCTIONS"] == {"max_samples": 5000}


def test_injected_parameters_strips_every_preview_prefixed_name_on_a_canonical_run() -> None:
    # 中文说明
    # 移除参数时按前缀匹配，无需维护参数名列表。
    #
    # `tests/generate_intermediates.py` 在 `research_preview=False` 时原样传入 `overrides["parameters"]`，
    # 因此遗漏的预览专用参数会传到 EXECUTION_TIER 仍为 "canonical" 的笔记本。
    # 拒绝这类参数的笔记本会在第一个单元格抛出异常。
    # 过去只按名称移除 `PREVIEW_REDUCTIONS`，而 `tests/overrides.yaml` 中以 `PREVIEW_` 开头的参数名
    # 已增至十四个，因此有十三个仍被传入。
    #
    # 测试特意用了一个虚构的名称。只有这项断言是固定名称列表无法满足的，
    # 因此实现一旦退回到使用列表，测试就会失败，不会仅凭四个真实名称便通过。
    #
    # 这并不意味着预览专用参数都无法传入标准运行。对 `us_equities_panel` 的 16-19 而言，
    # `MAX_SYMBOLS` 仅供预览使用，却没有前缀。下面的测试明确要求保留它，
    # 因为在其他笔记本中它是合法的标准运行参数。`injected_parameters` 的文档字符串
    # 说明了这一局限。
    """The strip is a prefix rule, not a list of names that has to be maintained.

    `tests/generate_intermediates.py` passes `overrides["parameters"]` verbatim with
    `research_preview=False`, so a preview-only name left in reaches a notebook whose
    EXECUTION_TIER is still "canonical" - and the notebooks that refuse one raise on their
    first cell. The strip named `PREVIEW_REDUCTIONS` alone while `tests/overrides.yaml` had
    grown to fourteen `PREVIEW_` names, so thirteen were passing through.

    The invented name is the point: it is the only assertion here that a named list cannot
    satisfy, so a regression to one fails rather than passing on the four real names.

    This does not claim no preview-only parameter can reach a canonical run. `MAX_SYMBOLS`
    is preview-only for `us_equities_panel` 16-19 and carries no prefix, and the test below
    pins that it survives because elsewhere it is a legitimate canonical parameter. That gap
    is named in `injected_parameters`' docstring.
    """
    overrides = {
        "PREVIEW_REDUCTIONS": {"max_folds": 1},
        "PREVIEW_LABELS": ["fwd_ret_21d"],
        "PREVIEW_MAX_PREDICTIONS": 4,
        "PREVIEW_MAX_BASELINE_ROWS": 2,
        "PREVIEW_SOMETHING_NOT_INVENTED_YET": 7,
    }
    declined = (
        injected_parameters(
            Path("case_studies/cme_futures/13_backtest.py"),
            overrides,
            None,
            research_preview=False,
        )
        or {}
    )
    leaked = sorted(key for key in declined if key.startswith("PREVIEW_"))
    assert not leaked, f"canonical injection carries preview-only parameters: {leaked}"


def test_injected_parameters_strips_the_device_and_the_name_that_carries_it() -> None:
    # 中文说明
    # 在深度学习配置项中，DEVICE 和 POPULATION_NAME 都仅供预览使用，且都没有该前缀。
    #
    # 深度学习笔记本将设备作为普通参数接收，因此覆盖文件中的参数名为
    # `DEVICE`，而 `generate_intermediates.py` 会在 `research_preview=False` 时读取同一配置项。
    # 此时注入这两个参数并不会报错：笔记本会用预览名称发布实际的模型总体，
    # 并报告成功。随后，`cme_futures` 会尝试在测试夹具中解析 `MODEL_POPULATION_NAMES`，
    # 但该夹具从未写入标准名称。
    """DEVICE and POPULATION_NAME are preview-only for a DL entry, and neither takes the prefix.

    A DL notebook takes the device as an ordinary parameter, so the override file spells it
    `DEVICE`, and `generate_intermediates.py` reads that same entry with `research_preview=False`.
    Injected there the pair does not fail: the notebook publishes a real population under the
    preview name and reports success, and `cme_futures` then resolves `MODEL_POPULATION_NAMES`
    against a fixture where the canonical name was never written.
    """
    parameters = {"DEVICE": "cpu", "POPULATION_NAME": "cme_futures-tabular_dl-preview"}
    resolved = injected_parameters(
        Path("case_studies/cme_futures/08_tabular_dl.py"),
        parameters,
        None,
        research_preview=False,
    )
    # `resolved or None`：移除后没有剩余参数，因此 papermill 不会注入参数单元格，
    # 笔记本会沿用自己声明的默认值，即 cuda 和标准模型总体。
    assert resolved is None
    assert parameters["DEVICE"] == "cpu", "the caller's entry must not be mutated"

    kept = injected_parameters(
        Path("case_studies/cme_futures/08_tabular_dl.py"),
        {"DEVICE": "cpu", "SUPERSEDES_POPULATION": "8c2c87299a47"},
        None,
        research_preview=False,
    )
    assert kept == {"SUPERSEDES_POPULATION": "8c2c87299a47"}


def test_injected_parameters_keeps_a_population_name_that_carries_no_device() -> None:
    # 中文说明
    # 移除操作以 DEVICE 是否存在为条件，因此会保留专为标准运行指定的名称。
    #
    # `fx_pairs` 的 13-16 需要标准执行层级，因此声明了 `research_preview: false`，
    # 同时指定 `fx_pairs:preflight`，以免在该层级发布实际的模型总体。
    # 除了夹具生成器，`tests/test_case_studies.py` 也会按这项配置运行。移除这个名称，
    # 就会让 CI 再次使用这项配置原本要避开的标准模型总体。
    """The strip is keyed on DEVICE, so it does not reach a name meant canonically.

    `fx_pairs` 13-16 declare `research_preview: false` because they need the canonical tier, and
    `fx_pairs:preflight` so that tier does not publish the real population. That is the entry
    `tests/test_case_studies.py` runs, not one the fixture generator alone sees, and removing the
    name would put a CI run back on the canonical population it was written to stay off.
    """
    parameters = {"POPULATION_NAME": "fx_pairs:preflight", "TOP_K": 2}
    assert (
        injected_parameters(
            Path("case_studies/fx_pairs/13_backtest.py"),
            parameters,
            None,
            research_preview=False,
        )
        == parameters
    )


def test_no_entry_pairs_a_device_with_a_canonical_ci_run() -> None:
    # 中文说明
    # 只有当 DEVICE 表示“此配置项在预览层级运行”时，上述移除规则才成立。
    #
    # 所有声明了 DEVICE 的配置项都保留了 `research_preview` 的默认值，因此对于这些配置项，
    # 只有 `generate_intermediates.py` 会进入 `injected_parameters` 的标准运行分支，
    # 其他调用方都不会。如果某项既声明了 DEVICE 又明确关闭预览，CI 就会按标准层级运行它，
    # 而移除规则会悄无声息地删去它的设备和模型总体名称。
    """The strip above is sound only while DEVICE means "this entry runs under the preview tier".

    Every entry that declares DEVICE leaves `research_preview` at its default, so the canonical
    branch of `injected_parameters` is reached for it by `generate_intermediates.py` and by
    nothing else. An entry that declared both would be a canonical run CI performs, and the strip
    would silently take its device and its population name away.
    """
    entries = yaml.safe_load((REPO_ROOT / "tests/overrides.yaml").read_text())
    paired = [
        key
        for key, entry in entries.items()
        if isinstance(entry, dict)
        and "DEVICE" in (entry.get("parameters") or {})
        and entry.get("research_preview") is False
    ]
    assert not paired, f"DEVICE on an entry CI runs canonically: {paired}"


def test_injected_parameters_keeps_everything_else_on_a_canonical_run() -> None:
    parameters = {"MAX_SYMBOLS": 5, "TOP_K": 2}
    assert (
        injected_parameters(
            Path("case_studies/cme_futures/13_backtest.py"),
            parameters,
            None,
            research_preview=False,
        )
        == parameters
    )


def test_canonical_run_drops_a_parameter_the_notebook_itself_refuses() -> None:
    # 中文说明
    # MAX_SYMBOLS 没有 PREVIEW_ 前缀，在这四个笔记本中仅供预览使用。
    #
    # 它们的标准运行分支遇到该参数就会抛出异常，因此原样传入它必然导致笔记本在
    # 第一个单元格失败。也不能把它加入按前缀移除的规则：前面的测试要求在其他笔记本中
    # 将它保留为合法的标准运行参数。因此，只有笔记本自身能给出答案，
    # 这里的检查便从笔记本中读取答案。
    """MAX_SYMBOLS carries no PREVIEW_ prefix and is preview-only for these four notebooks.

    Their canonical branch raises on it, so passing it through was a guaranteed failure on the
    notebook's first cell. It cannot be added to the prefix strip either - the entry above pins
    it as a legitimate canonical parameter elsewhere - so the only place that can answer is the
    notebook, and this reads its answer.
    """
    for stem in ("16_backtest", "17_portfolio_management", "18_risk_management", "19_costs"):
        py_path = REPO_ROOT / f"case_studies/us_equities_panel/{stem}.py"
        assert "MAX_SYMBOLS" in canonically_refused_parameters(py_path), stem
        resolved = injected_parameters(py_path, {"MAX_SYMBOLS": 5}, None, research_preview=False)
        # 没有可注入的参数时返回 None，papermill 不会收到空映射，而是收不到任何参数，
        # 因此这里约定笔记本一个参数也不会收到。
        assert not resolved, f"{stem} still receives a parameter it raises on"


def test_a_requirement_guard_is_not_read_as_a_refusal() -> None:
    # 中文说明
    # `16_backtest` 在同一分支中拒绝 MAX_SYMBOLS，并要求提供 PREDICTION_SET_NAMES。
    #
    # 两处都是 `if EXECUTION_TIER == "canonical":` 内的 `if ...: raise`。若将第二处理解为
    # 拒绝条件，就会移除标准运行所需的名称，因此必须区分这两种形式：
    # 拒绝条件直接对参数名取逻辑或，必需条件的检查则对参数名取反或进行比较。
    """`16_backtest` refuses MAX_SYMBOLS and requires PREDICTION_SET_NAMES in the same branch.

    Both are `if ...: raise` inside `if EXECUTION_TIER == "canonical":`. Reading the second as a
    refusal would strip the names the canonical run needs, so the two shapes have to be told
    apart: a refusal is a bare disjunction of names, a requirement negates or compares them.
    """
    refused = canonically_refused_parameters(
        REPO_ROOT / "case_studies/us_equities_panel/16_backtest.py"
    )
    assert "MAX_SYMBOLS" in refused
    assert "PREDICTION_SET_NAMES" not in refused


def test_the_flattened_and_guard_shape_is_read_too() -> None:
    # 中文说明
    # 同一个拒绝条件有两种写法，现有笔记本中两种都有。
    #
    # `cme_futures/13_backtest` 将拒绝条件嵌套在 `if EXECUTION_TIER == "canonical":` 内，
    # `sp500_options/13_portfolio_management` 则用一个 `and` 将条件合并。只识别
    # 嵌套写法，就无法保护采用合并写法的笔记本。
    """Two shapes express the same refusal and both are in the fleet.

    `cme_futures/13_backtest` nests the refusal inside `if EXECUTION_TIER == "canonical":`;
    `sp500_options/13_portfolio_management` flattens it into a single `and`. Reading only the
    nested one would leave the flattened notebooks unprotected.
    """
    assert canonically_refused_parameters(
        REPO_ROOT / "case_studies/sp500_options/13_portfolio_management.py"
    ) == {"PREVIEW_LABELS", "PREVIEW_MAX_BASELINE_CONFIGS"}
    assert canonically_refused_parameters(
        REPO_ROOT / "case_studies/cme_futures/13_backtest.py"
    ) == {"PREVIEW_LABELS", "PREVIEW_MAX_PREDICTIONS"}


def test_no_override_entry_declares_a_parameter_its_notebook_refuses_canonically() -> None:
    # 中文说明
    # 这项断言覆盖所有笔记本，使新增配置项无法悄然引入同一问题。
    #
    # 出现在这里的参数名在预览路径上不会报错，缩减设置会正常生效。
    # 在标准路径上，只有实际运行到该笔记本时才会失败。`us_equities_panel` 的
    # 16 到 19 超出了 `generate_intermediates.py` 默认的 `--through-stage 8` 所覆盖的阶段，
    # 因此这四项配置一直未被察觉。
    """The fleet-wide statement, so a new entry cannot reintroduce this silently.

    A name in this position does not fail loudly on the preview path - it reduces, correctly -
    and fails on the canonical path only when a run reaches that notebook. `us_equities_panel`
    16 through 19 sit above `generate_intermediates.py`'s default `--through-stage 8`, which is
    why four of them sat here unnoticed.
    """
    entries = yaml.safe_load((REPO_ROOT / "tests/overrides.yaml").read_text())
    leaked = {}
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        declared = set(entry.get("parameters") or {})
        py_path = REPO_ROOT / f"{key}.py"
        if not declared or not py_path.exists():
            continue
        resolved = injected_parameters(py_path, entry["parameters"], None, research_preview=False)
        refused = canonically_refused_parameters(py_path) & set(resolved or {})
        if refused:
            leaked[key] = sorted(refused)
    assert not leaked, f"canonical injection carries names the notebook raises on: {leaked}"


def test_injected_parameters_keeps_preview_reductions_under_the_preview_tier(
    tmp_path: Path,
) -> None:
    resolved = injected_parameters(
        REPO_ROOT / "case_studies/cme_futures/11_causal_dml.py",
        {"PREVIEW_REDUCTIONS": {"max_samples": 5000, "n_folds": 2}},
        tmp_path,
        research_preview=True,
    )
    assert resolved["PREVIEW_REDUCTIONS"]["max_samples"] == 5000
    assert resolved["EXECUTION_TIER"] == "preview"


def test_unusable_parameters_catches_a_preview_mapping_the_notebook_never_reads(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 仅声明 PREVIEW_REDUCTIONS，还不足以证明缩减设置传到了使用它的代码。
    #
    # 检查通过接收转换结果的映射来分析这些参数名。笔记本若声明了该映射却从不读取，
    # 所有缩减设置都会被丢弃。这样一来，预览运行虽标为预览，实际仍按标准规模执行，
    # 这正是该辅助函数要检测的问题。如果直接豁免所有经过转换的参数名，
    # 这样的笔记本就会通过检查。
    """Declaring PREVIEW_REDUCTIONS is not on its own proof the reduction reaches anything.

    The translated names are analysed through the mapping they are folded into. A notebook that
    declares the mapping and then never reads it discards every reduction, so the preview run is a
    canonical run wearing the preview label - which is what this helper exists to catch. Exempting
    the translated names outright would have passed it.
    """
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nPREVIEW_REDUCTIONS = {}\n\n# %%\nprint("nothing reads it")\n',
    )
    problems = unusable_parameters(py, sorted(PREVIEW_TRANSLATED_PARAMETERS))
    assert set(problems) == set(PREVIEW_TRANSLATED_PARAMETERS)
    for name, reason in problems.items():
        assert "never reads it" in reason
        assert "PREVIEW_REDUCTIONS" in reason, name


def test_unusable_parameters_catches_a_preview_mapping_rebound_before_any_read(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 在参数单元格下方重新绑定映射，会丢弃注入的缩减设置。
    #
    # 这里通过名称转换检查映射，判定条件与普通参数名的覆盖检查相同：
    # 参数单元格下方的每次读取都位于先重新绑定 PREVIEW_REDUCTIONS 的路径上，
    # 因此测试框架并入的设置无一能被读到。
    """A mapping rebound below the parameters cell throws the injected reductions away.

    Same condition as the overwrite check on an ordinary name, reached through the translation:
    every read below the parameters cell is on a path that rebinds PREVIEW_REDUCTIONS first, so
    nothing the harness folded in survives to be read.
    """
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nPREVIEW_REDUCTIONS = {}\n\n'
        "# %%\nPREVIEW_REDUCTIONS = {}\nprint(PREVIEW_REDUCTIONS)\n",
    )
    problems = unusable_parameters(py, sorted(PREVIEW_TRANSLATED_PARAMETERS))
    assert set(problems) == set(PREVIEW_TRANSLATED_PARAMETERS)
    for name, reason in problems.items():
        assert "overwrites the injected value" in reason, name
        assert "PREVIEW_REDUCTIONS" in reason, name


def test_unusable_parameters_catches_a_preview_mapping_rebound_above_every_reader(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 如果每次调用前都已重新绑定映射，即使有辅助函数读取该映射，也无法保留注入值。
    #
    # 对延迟读取是否给予豁免，取决于是否有代码可能读到注入值。这里的无条件重新绑定
    # 位于唯一的调用点之前，因此辅助函数每次读取的都是笔记本自己的映射，
    # 从未读到测试框架并入的缩减设置。此例经过了名称转换，
    # 因此也验证了将检查转向映射后，仍会分析读取该映射的代码，
    # 不会跳过这一步。
    """A helper that reads the mapping does not save it when the rebind runs before every call.

    The deferred-reader exemption asks whether anything can observe the injected value. Here the
    unconditional rebind sits above the only call site, so every read the helper performs sees the
    notebook's own mapping and none see the reductions the harness folded in. Reached through the
    translation, so it also pins that the redirect keeps the reader analysis rather than bypassing
    it.
    """
    py = _notebook(
        tmp_path,
        '# %% tags=["parameters"]\nPREVIEW_REDUCTIONS = {}\n\n'
        "# %%\ndef fit():\n    return dict(PREVIEW_REDUCTIONS)\n\n"
        "# %%\nPREVIEW_REDUCTIONS = {}\nprint(fit())\n",
    )
    problems = unusable_parameters(py, sorted(PREVIEW_TRANSLATED_PARAMETERS))
    assert set(problems) == set(PREVIEW_TRANSLATED_PARAMETERS)
    for name, reason in problems.items():
        assert "PREVIEW_REDUCTIONS" in reason, name


def test_a_complete_causal_mapping_is_not_given_a_fold_key_its_resolver_rejects(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 如果映射已用 `n_folds` 声明折数，就不得再将 `MAX_FOLDS` 并入该映射。
    #
    # `_QUICK_PARAMS` 为每个模型笔记本设置 `MAX_FOLDS`。过去，只要映射中没有
    # `folds` 这个确切的键，转换时就会将其添加进去。因果模型的覆盖配置声明了
    # `resolve_causal_request` 要求的四个字段，却没有一个名为 `folds`，因此触发了默认规则，
    # 导致请求在任何拟合开始前就被拒绝，报错为“unsupported DML preview reductions: ['folds']”。
    # 断言直接使用接收方自身的字段集合，
    # 因此即使该集合发生变化，检查也依然有效。
    """`MAX_FOLDS` must not reach a mapping that already states its fold count as `n_folds`.

    `_QUICK_PARAMS` sets `MAX_FOLDS` for every model notebook, and the translation used to
    add `folds` to any mapping that lacked that exact key. A causal override declares the four
    fields `resolve_causal_request` requires and none of them is named `folds`, so the default
    fired and the request was refused with "unsupported DML preview reductions: ['folds']"
    before any fit. The consumer's own field set is the assertion, so this stays true if that
    set changes.
    """
    from case_studies.utils.causal import _DML_PREVIEW_FIELDS

    declared = {
        "PREVIEW_REDUCTIONS": {
            "max_samples": 5000,
            "max_symbols": 5,
            "n_folds": 2,
            "n_placebo": 25,
        },
        "MAX_FOLDS": 2,
        "MAX_SYMBOLS": 5,
    }
    resolved = injected_parameters(
        REPO_ROOT / "case_studies/cme_futures/11_causal_dml.py",
        declared,
        tmp_path,
        research_preview=True,
    )
    reductions = resolved["PREVIEW_REDUCTIONS"]
    assert set(reductions) == _DML_PREVIEW_FIELDS
    assert reductions["n_folds"] == 2


def test_a_model_mapping_without_a_fold_count_still_gets_one(tmp_path: Path) -> None:
    # 中文说明
    # 如果笔记本自身没有声明折数，仍会应用这项转换。
    """The translation still applies where the notebook states no fold count of its own."""
    resolved = injected_parameters(
        REPO_ROOT / "case_studies/cme_futures/10a_pca.py",
        {"PREVIEW_REDUCTIONS": {"max_samples": 5000}, "MAX_FOLDS": 2},
        tmp_path,
        research_preview=True,
    )
    assert resolved["PREVIEW_REDUCTIONS"]["folds"] == [0, 1]


# --- gpu_skip_reason -------------------------------------------------------------------------
#
# `gpu:` 指定的是所需能力，仅有显卡并不一定满足要求。当前使用的两种能力各有不同的检查方式，
# 一台机器可能只具备其中一种。本仓库的依赖锁定文件解析到 PyPI 上的 LightGBM wheel 包，
# 该包在构建时未启用 `-DUSE_CUDA=1`，因此配有 NVIDIA 显卡的机器满足 `torch` 的要求，
# 却不满足 `lightgbm_cuda` 的要求。此前对 LightGBM 笔记本使用 torch 检查，导致第 19 章的四个笔记本
# 本应跳过，却实际运行并在 `fit()` 处失败。


def _capabilities(monkeypatch, *, torch_cuda: bool, lightgbm_cuda: bool) -> None:
    # 中文说明
    # 模拟一台具备指定能力的机器，不受当前机器实际能力的影响。
    """Present a machine with the named capabilities, whatever this one has."""
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: torch_cuda)),
    )
    # 同一测试中较早的调用已替换过该探测函数，因此缓存可能已不存在。
    clear = getattr(pm_helpers._cuda_lightgbm_probe, "cache_clear", None)
    if clear is not None:
        clear()
    monkeypatch.setattr(
        pm_helpers,
        "_cuda_lightgbm_probe",
        lambda: None if lightgbm_cuda else "the installed LightGBM has no CUDA build",
    )


def test_no_gpu_declaration_never_skips(monkeypatch) -> None:
    _capabilities(monkeypatch, torch_cuda=False, lightgbm_cuda=False)
    assert pm_helpers.gpu_skip_reason({}) is None
    assert pm_helpers.gpu_skip_reason({"gpu": False}) is None


def test_gpu_true_still_means_torch(monkeypatch) -> None:
    # 中文说明
    # 引入能力声明之前的写法仍保留原意。
    """The spelling that predates capabilities keeps its meaning."""
    _capabilities(monkeypatch, torch_cuda=True, lightgbm_cuda=False)
    assert pm_helpers.gpu_skip_reason({"gpu": True}) is None
    _capabilities(monkeypatch, torch_cuda=False, lightgbm_cuda=True)
    assert "torch reports no CUDA device" in pm_helpers.gpu_skip_reason({"gpu": True})


def test_a_lightgbm_notebook_skips_where_only_torch_has_a_card(monkeypatch) -> None:
    # 中文说明
    # 机器配有 NVIDIA 显卡，但安装的 LightGBM 无法使用它。
    """An NVIDIA card, and a LightGBM that cannot use it."""
    _capabilities(monkeypatch, torch_cuda=True, lightgbm_cuda=False)
    reason = pm_helpers.gpu_skip_reason({"gpu": "lightgbm_cuda"})
    assert reason is not None and "no CUDA build" in reason


def test_a_torch_notebook_runs_where_only_torch_has_a_card(monkeypatch) -> None:
    # 中文说明
    # 在同一台机器上，仅要求 torch 具备 GPU 能力的笔记本不应被跳过。
    """The same machine must not skip a notebook that only ever asks torch."""
    _capabilities(monkeypatch, torch_cuda=True, lightgbm_cuda=False)
    assert pm_helpers.gpu_skip_reason({"gpu": "torch"}) is None


def test_a_notebook_naming_both_needs_both(monkeypatch) -> None:
    _capabilities(monkeypatch, torch_cuda=True, lightgbm_cuda=True)
    assert pm_helpers.gpu_skip_reason({"gpu": ["torch", "lightgbm_cuda"]}) is None
    _capabilities(monkeypatch, torch_cuda=True, lightgbm_cuda=False)
    assert pm_helpers.gpu_skip_reason({"gpu": ["torch", "lightgbm_cuda"]}) is not None
    _capabilities(monkeypatch, torch_cuda=False, lightgbm_cuda=True)
    assert pm_helpers.gpu_skip_reason({"gpu": ["torch", "lightgbm_cuda"]}) is not None


def test_an_unknown_capability_is_refused_rather_than_ignored(monkeypatch) -> None:
    # 中文说明
    # 不能把拼写错误理解为“不需要 GPU”，从而允许笔记本在任意机器上运行。
    """A typo must not read as "no GPU needed" and let the notebook run anywhere."""
    _capabilities(monkeypatch, torch_cuda=False, lightgbm_cuda=False)
    with pytest.raises(ValueError, match="cude"):
        pm_helpers.gpu_skip_reason({"gpu": "cude"})


def test_every_declared_capability_in_overrides_is_one_the_guard_knows() -> None:
    # 中文说明
    # 如果 `gpu:` 的取值没有对应的实现，逐个收集笔记本测试时就会抛出异常。
    """A `gpu:` value nothing implements would raise at collection, one notebook at a time."""
    overrides = yaml.safe_load((REPO_ROOT / "tests/overrides.yaml").read_text())
    for key, entry in overrides.items():
        declared = (entry or {}).get("gpu")
        if not declared or declared is True:
            continue
        names = [declared] if isinstance(declared, str) else list(declared)
        unknown = [n for n in names if n not in pm_helpers.GPU_CAPABILITIES]
        assert not unknown, f"{key} declares gpu: {declared!r}, unknown: {unknown}"


def test_the_real_probe_runs_and_stays_quiet_under_pytest_capture(capfd) -> None:
    # 中文说明
    # 探测函数会重定向文件描述符 2，而 pytest 也持有该描述符。
    #
    # 在 `--capture=sys` 模式下，`sys.stderr.fileno()` 会抛出 `UnsupportedOperation`。在默认的
    # `--capture=fd` 模式下，它指向捕获文件，而非 LightGBM 写入的流，
    # 因此探测函数直接按编号使用文件描述符 2。这里的其他测试都会替换探测函数，
    # 恰好覆盖不到这种交互。本测试会调用真正的探测函数。
    """The probe redirects descriptor 2, and pytest is also holding it.

    `sys.stderr.fileno()` raises `UnsupportedOperation` under `--capture=sys` and names the
    capture file rather than the stream LightGBM writes to under the default `--capture=fd`,
    so the probe takes descriptor 2 by number. Every other test here replaces the probe, which
    would leave that exact interaction uncovered. This one calls it.
    """
    pm_helpers._cuda_lightgbm_probe.cache_clear()
    try:
        result = pm_helpers._cuda_lightgbm_probe()
        assert result is None or isinstance(result, str)
        out, err = capfd.readouterr()
        assert "LightGBM" not in err, f"the probe leaked its own failure to stderr: {err!r}"
        # 探测结束后，文件描述符 2 必须仍可正常使用，否则后续每个写入 stderr 的测试
        # 都会在与此处相距甚远的位置失败。
        os.write(2, b"")
    finally:
        pm_helpers._cuda_lightgbm_probe.cache_clear()


def test_a_busy_card_is_not_reported_as_a_missing_build(monkeypatch) -> None:
    # 中文说明
    # 共享硬件上的运行时故障不能被误判为已安装软件本身的特性。
    #
    # 这里的多个测试任务共用一张 3090 显卡，因此即使安装的构建版本完全支持 CUDA，
    # CUDA 内存分配也可能失败。两种情况都要跳过，因为拿不到显卡的笔记本无法运行，
    # 但跳过原因必须说明是哪一种情况。否则从日志上看，短暂的资源争用与安装了未启用
    # -DUSE_CUDA=1 的 wheel 包无法区分，又得有人从头推导如何检查 LightGBM 的 CUDA 支持。
    """A runtime failure on shared hardware must not read as a property of the installation.

    One 3090 carries several lanes here, so a CUDA allocation can fail while the build is
    perfectly capable. Both cases skip - a notebook that cannot get a card cannot run - but the
    reason has to say which, or a contention blip is indistinguishable in the log from a wheel
    built without -DUSE_CUDA=1, and someone re-derives the LightGBM CUDA check from scratch.
    """
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True)),
    )
    clear = getattr(pm_helpers._cuda_lightgbm_probe, "cache_clear", None)
    if clear is not None:
        clear()
    monkeypatch.setattr(
        pm_helpers,
        "_cuda_lightgbm_probe",
        lambda: "the CUDA LightGBM probe failed for another reason: CUBLAS_STATUS_ALLOC_FAILED",
    )
    reason = pm_helpers.gpu_skip_reason({"gpu": "lightgbm_cuda"})
    assert "no CUDA build" not in reason
    assert "CUBLAS_STATUS_ALLOC_FAILED" in reason


def test_the_missing_build_message_is_the_one_lightgbm_actually_raises() -> None:
    # 中文说明
    # 探测函数依赖 LightGBM 自身的报错措辞，因此版本更新若改变措辞，检查就不能无声通过。
    #
    # 只有安装了不支持 CUDA 的构建版本时才能观察到这条消息，所有 CI 运行器和这台工作站都属于这种情况。
    # 如果构建版本支持 CUDA，就没有消息需要核对，也没有可能过时的措辞，因此测试会跳过，
    # 以免仅仅因为机器比编写测试时使用的机器配置更好就报失败。
    """The probe keys on LightGBM's own wording, so a version change must not pass silently.

    Only observable where the build lacks CUDA, which is every CI runner and this workstation.
    Where the build has it there is no message to check and nothing to go stale, so the test
    skips rather than failing on a machine that is better equipped than the one it was written on.
    """
    lgb = pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    pm_helpers._cuda_lightgbm_probe.cache_clear()
    if pm_helpers._cuda_lightgbm_probe() is None:
        pytest.skip("this LightGBM has a CUDA build, so it raises no message to key on")
    with pytest.raises(Exception, match=pm_helpers._NO_CUDA_BUILD) as caught:
        lgb.train(
            {"objective": "binary", "device_type": "cuda", "verbose": -1, "num_leaves": 2},
            lgb.Dataset(np.zeros((20, 2)), label=np.arange(20) % 2),
            num_boost_round=1,
        )
    assert pm_helpers._NO_CUDA_BUILD in str(caught.value)
