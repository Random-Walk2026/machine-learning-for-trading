# 中文说明
# 在没有其他途径可以判断的执行路径上，究竟是哪个笔记本登记了这次训练运行？
#
# `training_runs.entry_point` 列记录了答案。2026-09-12，九个生产注册库的 1,160 行记录中，有 785 行的这一列为 NULL。这些记录全都来自调用 `open_study` 时未传入 `entry_point=` 的笔记本。在内核中始终无法推断出这个值：papermill 执行的是临时 `.ipynb` 文件，`__file__` 不存在，而且在 papermill 运行期间分别从 `os.environ`、`globals()` 和 `dir()` 中查找 `PAPERMILL_*`，得到的都是空集合。只有启动器知道笔记本的名称，因此它把名称写入 `ML4T_ENTRY_POINT`，供研究对象在调用方未指定名称时读取。
#
# 这里的每个测试都检查已登记的记录或已构建的请求，从不直接检查环境变量本身。环境变量只是传值机制，如果测试只检查这个机制，那么无论目标列是否已填入值，测试都会通过。
"""Which notebook registered a training run, on the path where nothing else can say.

`training_runs.entry_point` is the column that answers it, and it was NULL for 785 of the
1,160 rows across the nine production registries on 2026-09-12 - every row written by a
notebook that did not pass `entry_point=` to `open_study`. The value was never derivable
inside the kernel: under papermill the executing file is a temporary `.ipynb`, `__file__` is
absent, and probing a live papermill run for `PAPERMILL_*` in `os.environ`, in `globals()`
and in `dir()` returns three empty collections. The launcher is the only party that knows,
so it says so in `ML4T_ENTRY_POINT` and the study reads it when the caller named nothing.

Every test here asserts on a registered row or on a built request, never on the environment
variable itself: the variable is the mechanism, and a test that checks the mechanism passes
whether or not the column it exists for is filled.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from case_studies.research.configs import model_requests
from case_studies.research.workspace import Study, open_study
from tests.test_research_contract_catalog import _resolved_spec
from tests.test_research_workspace import _seed_release


def _registered_entry_point(study: Study) -> str | None:
    # 中文说明
    # 返回注册库为一次刚登记的训练运行实际保存的列值。
    """The column as the registry holds it, for one freshly registered training run."""
    training = study.results.register_training(_resolved_spec())
    db_path = Path(study.root) / "run_log" / "registry.db"
    assert db_path.exists(), f"no registry under {study.root}"
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            "SELECT entry_point FROM training_runs WHERE training_hash = ?", (training.hash,)
        ).fetchone()
    finally:
        db.close()
    assert row is not None, f"{training.hash} registered no row"
    return row[0]


def _study(tmp_path: Path, **kwargs) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path), **kwargs
    )


class TestTheColumnTheRegistryWrites:
    def test_a_run_records_the_notebook_the_runner_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ML4T_ENTRY_POINT", "08_tabular_dl")
        assert _registered_entry_point(_study(tmp_path)) == "08_tabular_dl"

    def test_the_same_run_records_nothing_when_no_one_names_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # 这里重现了此次修复针对的状态，也为上面的测试提供了对照。
        #
        # 调用完全相同，唯一区别是没有指明哪个笔记本发起了调用。缺少名称时，该列为 NULL，九个生产注册库中就有大量这样的记录。这里显式断言这一行为，以便将来若要把入口点改为必填项，就必须重新决定此处应有的行为，避免上面的测试因另一个原因也能通过。
        """The state this closes, and the control for the test above.

        Identical call, one difference: nobody said which notebook. Without it the column is
        NULL, which is what the nine production registries are full of. It is asserted rather
        than left implicit so that a change making the entry point mandatory has to come here
        and decide, rather than turning the test above green for a second reason.
        """
        monkeypatch.delenv("ML4T_ENTRY_POINT", raising=False)
        assert _registered_entry_point(_study(tmp_path)) is None

    def test_the_notebook_wins_over_the_runner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # 笔记本自行指定名称时，启动器认定的名称不会覆盖它。
        #
        # 正是这一情形保证了可以放心使用运行器提供的值：已经传入 `entry_point=` 的 20 个笔记本仍会原样记录各自传入的值，因此引入环境变量不会悄然改写原本正确的值。
        """A notebook that names itself is not overruled by the launcher's idea of it.

        This is the case that keeps the runner's value safe to trust: the 20 notebooks that
        already pass `entry_point=` keep recording exactly what they pass, so adopting the
        environment cannot silently rewrite a value that was already right.
        """
        monkeypatch.setenv("ML4T_ENTRY_POINT", "99_wrong")
        study = _study(tmp_path, entry_point="11b_ipca")
        assert _registered_entry_point(study) == "11b_ipca"

    @pytest.mark.parametrize(
        "named",
        [
            "case_studies/etfs/08_tabular_dl.py",
            "/abs/case_studies/etfs/08_tabular_dl.ipynb",
            "08_tabular_dl",
        ],
    )
    def test_a_path_or_a_suffix_records_the_same_stem(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
    ) -> None:
        # 中文说明
        # 无论启动器持有的名称是什么形式，该列都采用统一的写法。
        #
        # `nasdaq100_microstructure` 中已经同时存在 `14_backtest.py` 和 `06_linear` 两种写法。如果列值有时带扩展名，每次查询就都得去掉扩展名。
        """One spelling in the column, whatever the launcher happens to hold.

        `nasdaq100_microstructure` already carries a `14_backtest.py` beside its `06_linear`,
        and a column that sometimes has an extension is a column every query has to strip.
        """
        monkeypatch.setenv("ML4T_ENTRY_POINT", named)
        assert _registered_entry_point(_study(tmp_path)) == "08_tabular_dl"

    def test_an_empty_value_is_absence_not_a_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ML4T_ENTRY_POINT", "")
        assert _registered_entry_point(_study(tmp_path)) is None


class TestTheOtherWaysIn:
    # 中文说明
    # `open_study` 有四条可获得 `Study` 对象的分支，其中三条不经过 `Study.open`。
    """`open_study` has four branches to a `Study`, and three of them are not `Study.open`."""

    def test_the_isolated_preview_branch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # 每次 CI 检出和每次全新克隆都会走这条分支。
        #
        # 它直接创建 `Study` 对象，不经过构造方法，因此若只在类方法中加入解析逻辑，唯独这一处不会生效。
        """The branch every CI checkout and every clean clone takes.

        It builds a `Study` directly rather than through a constructor, so it is the one place
        a resolver added to the classmethods alone would not reach.
        """
        monkeypatch.setenv("ML4T_ENTRY_POINT", "11e_supervised_autoencoder.py")
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "isolated",
            release_root=_seed_release(tmp_path),
        )
        assert not (preview.root / "run_log").is_symlink()
        assert preview.execution_tier.value == "preview"
        assert preview.entry_point == "11e_supervised_autoencoder"

    def test_a_read_only_study_over_one_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ML4T_ENTRY_POINT", "19_strategy_analysis")
        release = _seed_release(tmp_path)
        study = Study.at(release / "case_studies" / "etfs")
        assert study.entry_point == "19_strategy_analysis"


class TestTheProvenanceFieldAgrees:
    def test_a_request_takes_the_notebook_from_the_study(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # `notebook_path` 和 `entry_point` 回答的是同一个问题，因此应取同一个值。
        #
        # 笔记本若同时传入这两个参数，就得把同一个字符串写两次。已有记录显示了这种做法的代价：`us_equities_panel` 有 96 行填了 `notebook_path`，入口点列却为 NULL，而 `fx_pairs` 和 `cme_futures` 合计有 263 行两项都没填。
        """`notebook_path` and `entry_point` answer one question, so they take one answer.

        A notebook that passed both said the same string twice, and the corpus shows what that
        costs: `us_equities_panel` fills `notebook_path` on 96 rows whose column is NULL, while
        `fx_pairs` and `cme_futures` fill neither on 263.
        """
        monkeypatch.setenv("ML4T_ENTRY_POINT", "07_gbm")
        study = _study(tmp_path)
        request = study.model(
            family="gbm",
            label="fwd_ret_21d",
            config_name="lgbm_s",
            overrides={},
            execution_tier="canonical",
            preview_reductions={},
        )
        assert request.notebook == "07_gbm"

    def test_an_explicit_notebook_still_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ML4T_ENTRY_POINT", "07_gbm")
        study = _study(tmp_path)
        request = study.model(
            family="gbm",
            label="fwd_ret_21d",
            config_name="lgbm_s",
            overrides={},
            execution_tier="canonical",
            preview_reductions={},
            notebook="07_gbm_variant",
        )
        assert request.notebook == "07_gbm_variant"


def test_model_requests_carries_it_to_every_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import polars as pl

    monkeypatch.setenv("ML4T_ENTRY_POINT", "06_linear")
    study = _study(tmp_path)
    catalog = pl.DataFrame(
        {
            "family": ["linear", "linear"],
            "label": ["fwd_ret_21d", "fwd_ret_21d"],
            "config_name": ["ridge_s", "lasso_s"],
        }
    )
    requests = model_requests(study, catalog)
    assert [request.notebook for request in requests] == ["06_linear", "06_linear"]


def test_the_runner_puts_the_stem_in_front_of_the_kernel(tmp_path: Path) -> None:
    # 中文说明
    # 另一半流程要实际经过 papermill 才能检验。
    #
    # 上面的测试都在当前进程中打开研究对象，进程环境由测试设定。这个测试用实际的运行器执行一个真正的笔记本，再从内核中读取它收到的值，因为这个值必须传过这一环：papermill 只把 `os.environ` 转发给内核，整个机制都依赖启动器在调用 `pm.execute_notebook` 之前设置好环境变量。没有这个测试，即使删掉 `pm_helpers` 中的那一行，其余测试也都会通过。
    #
    # 选择在子进程中执行，而非在当前进程内执行，并非为了让代码更整洁。`run_notebook` 调用 `pm.execute_notebook`，后者通过 asyncio 驱动内核，因此这个测试能否保持隔离，取决于同一会话中的其他代码对解释器的 asyncio 做过什么。编写这个测试的起因是，`tests/test_async_utils.py` 曾在当前进程内应用 `nest_asyncio`，之后执行的每个笔记本都抛出了 `RuntimeError: Timeout should be used inside a task`：测试在本地通过，在 `test-unit` 中却失败了，当时其余 5,377 个测试均已通过。
    #
    # 这种状态泄漏已从源头修复：`test_async_utils.py` 现在在子进程中执行其唯一的嵌套事件循环用例，并在结束时通过断言确认 `asyncio.run` 和 `asyncio.Task` 均未被改动。因此，这个测试已无须防范当时的风险。它仍在子进程中执行，因为只有使用全新的解释器，测到的才是启动器本身的行为，而非测试恰好所在会话的行为，而且下次有代码给 asyncio 打补丁时，也不会预先通知。
    """The other half, measured through papermill rather than around it.

    Everything above opens a study in this process, where the environment is whatever the test
    set. This runs a real notebook through the real runner and asks the kernel what it received,
    because that is the step the value has to survive: papermill forwards `os.environ` to the
    kernel and nothing else, and the whole mechanism rests on the launcher setting it before it
    calls `pm.execute_notebook`. Without this, deleting that line in `pm_helpers` leaves every
    other test green.

    Driven in a subprocess rather than in-process, and that is not tidiness. `run_notebook` calls
    `pm.execute_notebook`, which drives a kernel through asyncio, so this test is only as isolated
    as whatever else in the session has touched the interpreter's asyncio. It was written because
    `tests/test_async_utils.py` applied `nest_asyncio` in-process and every notebook executed after
    it raised `RuntimeError: Timeout should be used inside a task`: green locally, red in
    `test-unit` at 5,377 other tests passing.

    That leak is fixed at its source - `test_async_utils.py` now drives its one nested-loop case in
    a subprocess and asserts on the way out that it left `asyncio.run` and `asyncio.Task` alone -
    so this no longer defends against a live hazard. It stays a subprocess anyway, because a fresh
    interpreter is the only form in which this test measures the launcher rather than the session
    it happens to run in, and the next thing to patch asyncio will not announce itself either.
    """
    import subprocess
    import sys

    from jupyter_client.kernelspec import find_kernel_specs

    # 明确指出失败原因，不跳过测试。如果没有安装内核规格，测试会在 jupytext 内部报错 `KeyError: Please choose a kernel name among dict_keys([])`，这条消息并未说明问题所在。如果跳过测试，唯一检验运行器的测试就会从唯一执行它的作业中悄然缺席。为此，`test-unit` 会安装 `ipykernel`。
    assert find_kernel_specs(), (
        "no jupyter kernelspec is installed, so no test here can execute a notebook - "
        "the test-unit venv in .github/workflows/test.yml installs ipykernel for this"
    )

    probe = tmp_path / "42_probe_entry_point.py"
    probe.write_text(
        "# %%\n"
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        'Path(os.environ["ML4T_PROBE_OUT"]).write_text(str(os.environ.get("ML4T_ENTRY_POINT")))\n'
    )
    seen = tmp_path / "seen.txt"
    driver = (
        "from pathlib import Path\n"
        "from tests.pm_helpers import run_notebook\n"
        f"result = run_notebook(py_path=Path({str(probe)!r}), parameters={{}}, timeout=120,\n"
        f"                      output_dir=Path({str(tmp_path / 'out')!r}),\n"
        f"                      extra_env={{'ML4T_PROBE_OUT': {str(seen)!r}}})\n"
        "print('STATUS:', result['status'], result.get('error'))\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(repo_root),
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "STATUS: ok" in completed.stdout, completed.stdout + completed.stderr
    assert seen.read_text() == "42_probe_entry_point"
