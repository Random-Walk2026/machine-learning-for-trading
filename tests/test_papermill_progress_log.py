# 中文说明
# 同时运行的两个笔记本不能写入同一个进度日志。
#
# `run_notebook` 将各单元格的执行进度写入以 `"w"` 模式打开的文件，
# 过去仅按笔记本去掉扩展名后的文件名来区分日志。所有九个案例和各章的笔记本都使用
# `04_model_based_features`、`12_backtest` 和 `05_evaluation` 这些文件名，
# 因此两个窗格运行不同笔记本时，会相互截断对方的日志。
#
# 2026-08-05，`cs-sp500_options` 在执行自己的
# `04_model_based_features` 时观察到了这一问题：日志里是 `params={'GARCH_MIN_OBS': 50, 'MAX_SYMBOLS':
# 5, 'N_RESTARTS': 1}`，这组参数对应 `tests/overrides.yaml` 中的 **etfs** 条目，
# 由另一个窗格写入。
#
# 后果不只是丢失日志。`work/2026-08-05-ci-green/PROTOCOL.md` 指定通过这个文件
# 查看卡住的笔记本停在哪个单元格，“这样比等待异常回溯更快”。
# 因此，在并发运行时，排查卡死问题的智能体读到的单元格进度
# 其实属于另一个案例。错误却看似可信的信息，
# 比没有信息更糟。
"""Two notebooks running at once must not write to the same progress log.

`run_notebook` writes cell-level progress to a file that is opened with mode `"w"`,
and it used to be keyed on the notebook's stem alone. `04_model_based_features`,
`12_backtest` and `05_evaluation` are stems shared by all nine case studies and by
chapter notebooks, so two panes running different notebooks truncated each other.

Observed on 2026-08-05 while `cs-sp500_options` was executing its own
`04_model_based_features`: the log held `params={'GARCH_MIN_OBS': 50, 'MAX_SYMBOLS':
5, 'N_RESTARTS': 1}`, which is the **etfs** entry in `tests/overrides.yaml`, written
by a different pane.

The cost is not a lost log. `work/2026-08-05-ci-green/PROTOCOL.md` names this file as
the way to see which cell a hanging notebook is on, "which is faster than waiting for
the traceback" - so under concurrency an agent debugging a hang reads cell progress
belonging to a different case study. Wrong and plausible at the same time is worse
than absent.
"""

from __future__ import annotations

import os
from pathlib import Path

from tests.pm_helpers import REPO_ROOT, _progress_log_path


def test_the_same_stem_in_two_case_studies_gets_two_logs():
    # 中文说明
    # 实际观察到的日志文件名冲突。
    """The collision that was actually observed."""
    etfs = _progress_log_path(REPO_ROOT / "case_studies/etfs/04_model_based_features.py")
    options = _progress_log_path(
        REPO_ROOT / "case_studies/sp500_options/04_model_based_features.py"
    )

    assert etfs != options


def test_two_panes_running_the_same_notebook_get_two_logs():
    # 中文说明
    # 仅靠路径无法区分这两次运行，两个窗格运行同一任务是常有的事。
    """The path alone does not separate them; two panes run the same job all the time."""
    path = REPO_ROOT / "case_studies/etfs/04_model_based_features.py"

    assert str(os.getpid()) in _progress_log_path(path).name


def test_the_log_still_matches_the_glob_the_tooling_uses():
    # 中文说明
    # 操作手册中使用了 `grep -l FAIL /tmp/ml4t-pm-*.log`，这条命令必须继续有效。
    """`grep -l FAIL /tmp/ml4t-pm-*.log` is in the runbooks and has to keep working."""
    log = _progress_log_path(REPO_ROOT / "case_studies/etfs/04_model_based_features.py")

    assert log.parent == Path("/tmp")
    assert log.match("ml4t-pm-*.log")


def test_the_name_says_which_notebook_it_is():
    # 中文说明
    # 读者同时打开多个日志时，必须能根据文件名区分它们。
    """A reader with several logs open has to be able to tell them apart by name."""
    log = _progress_log_path(REPO_ROOT / "case_studies/sp500_options/04_model_based_features.py")

    assert "case_studies_sp500_options_04_model_based_features" in log.name


def test_a_notebook_outside_the_repo_still_gets_a_log(tmp_path: Path):
    # 中文说明
    # 如果路径位于仓库外，`relative_to` 会抛出异常。如果因此丢失日志，
    # 用户恰好会在运行非常规任务时失去诊断信息。
    """`relative_to` raises for a path outside the repo, and losing the log to that
    would take the diagnostics away exactly when someone is running something unusual.
    """
    log = _progress_log_path(tmp_path / "scratch_notebook.py")

    assert "scratch_notebook" in log.name
    assert log.match("ml4t-pm-*.log")
