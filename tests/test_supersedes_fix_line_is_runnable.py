# 中文说明
# 针对未声明代次的修复提示行必须打印一条切实可用的命令。
#
# 这行提示原先让读者“在即将启动运行的工作树中，找到执行冻结的笔记本，
# 在其 SUPERSEDES_* 映射中声明该代次”。这样做会改动源码，
# 而每个已经运行过的冻结笔记本都已打上标记，因此都会返回 STALE，
# 需要完整重新渲染。冻结十二个当前代次的五个 ``us_equities_panel`` 笔记本
# 重新渲染共需 44.15 h。
#
# 提示现在给出的办法是在启动时传参，但这里有一个陷阱，因此要用测试验证，
# 不能只看提示文本。``papermill -p`` 仅支持标量：``_resolve_type`` 返回 True/False/None/int/
# float，其他情况下则原样返回字符串。因此 ``-p SUPERSEDES_SETS '{"x": "live"}'`` 注入的是
# str，等到拟合结束、执行冻结时，``SUPERSEDES_SETS.get(...)`` 就会引发 AttributeError，
# 结果比原本想避免的重新渲染还糟。``nb-run.sh`` 的 ``KEY:json=``
# 形式通过 ``papermill -y`` 传入只有一个键的 YAML 文档，实际传入的值是 dict。
# 本测试确保输出的提示行指明这种形式，并且按照运行脚本的方式解析后，
# 得到的确实是映射。
"""The undeclared-generation fix line must print a command that works.

The line told the reader to declare the generation "in the freezing notebook's
SUPERSEDES_* mapping, in the worktree you are about to launch". That is a source edit,
every freezing notebook that has already run is stamped, so it returns STALE and owes a
full re-render - 44.15 h across the five ``us_equities_panel`` notebooks that freeze the
twelve live generations.

The launch-time route it now names has one trap, which is why this is a test rather than
a reading. ``papermill -p`` is scalar-only: ``_resolve_type`` returns True/False/None/int/
float and otherwise the bare string, so ``-p SUPERSEDES_SETS '{"x": "live"}'`` injects a
str and ``SUPERSEDES_SETS.get(...)`` raises AttributeError at the freeze, after the fit -
strictly worse than the re-render it was meant to avoid. ``nb-run.sh``'s ``KEY:json=``
form passes a one-key YAML document (``papermill -y``) and delivers a real dict. This
pins that the emitted line names that form and that parsing it the way the runner does
yields a mapping.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "check_supersedes_literals", REPO / "scripts" / "check_supersedes_literals.py"
)
assert _spec and _spec.loader
_checker = importlib.util.module_from_spec(_spec)
sys.modules["check_supersedes_literals"] = _checker
_spec.loader.exec_module(_checker)


def _fix_line() -> str:
    # 中文说明
    # 直接取检查器针对一个未声明代次生成的消息，而非其副本。
    """The checker's own message for one undeclared generation, not a copy of it."""
    finding = _checker.Finding(
        "us_equities_panel",
        "13a_pca.py",
        "55f27fb9218f",
        "undeclared",
        "detail",
        "SUPERSEDES_SETS",
        _checker.SUPERSEDES_LIVE,
        "us-equities-fwd-ret-1d-pca-v1",
    )
    return _checker.undeclared_fix(finding)


def test_the_fix_line_names_the_structured_parameter_form() -> None:
    line = _fix_line()
    assert "SUPERSEDES_SETS:json=" in line
    # `-p` 这种形式会悄无声息地传入字符串。提示中不得推荐这种形式。
    assert "-p SUPERSEDES_SETS" not in line


def test_the_suggested_value_parses_the_way_nb_run_parses_it() -> None:
    # 中文说明
    # `nb-run.sh` 以 `:json=` 为分隔符拆分参数，再用 `json.loads` 解析右侧的内容。
    """`nb-run.sh` splits on `:json=` and `json.loads` the right-hand side."""
    line = _fix_line()
    match = re.search(r"(\w+):json='(.*)' to nb-run\.sh", line)
    assert match, line
    key, raw = match.group(1), match.group(2)
    value = json.loads(raw)
    assert isinstance(value, dict), f"{raw!r} must be a mapping, not {type(value).__name__}"
    assert value == {"us-equities-fwd-ret-1d-pca-v1": "live"}
    # 运行脚本交给 papermill 的是只有一个键的 YAML 文档，因此参数值能保留为
    #  dict，而使用 `-p` 就做不到这一点。
    assert json.loads(json.dumps({key: value})) == {"SUPERSEDES_SETS": value}


def test_papermill_p_would_not_survive_as_a_mapping() -> None:
    # 中文说明
    # 用 papermill 自身的类型转换行为验证这行提示不能推荐 `-p` 的原因。
    """The reason the line cannot say `-p`, asserted against papermill's own coercion."""
    from papermill.cli import _resolve_type

    delivered = _resolve_type('{"us-equities-fwd-ret-1d-pca-v1": "live"}')
    assert isinstance(delivered, str)
    assert not hasattr(delivered, "get")


def _findings(*specs) -> list:
    # 中文说明
    # 单个笔记本的检查结果，与 `check_all` 会返回的结果一致。
    """Findings for one notebook, as `check_all` would return them."""
    return [
        _checker.Finding(
            "us_equities_panel",
            "07_gbm.py",
            declared,
            status,
            "detail",
            parameter,
            "live",
            label,
        )
        for parameter, label, declared, status in specs
    ]


class TestOneLaunchCarriesEveryEntry:
    # 中文说明
    # 只要一个笔记本有多个条目需要处理，逐条给出修复提示就是错误的。
    #
    # Papermill 通过替换笔记本中已有的参数绑定来注入参数。因此，如果启动时
    # 传入的 `SUPERSEDES_SETS` 映射只有一个键，笔记本声明的其他键
    # 就会全部丢失，相应条目也都会变成未声明状态。等到同样的拟合完成后，
    # 运行仍会在原本要修复的冻结环节被拒绝。2026-09-14 对 `us_equities_panel` 的实测结果表明，
    # `07_gbm` 有六个条目需要处理，另有五个笔记本各有两个。因此，若照着这些
    # 单键提示逐字执行，每个笔记本启动时都只会带上一个键。
    """A per-finding fix line is wrong for any notebook owing more than one entry.

    Papermill injects a parameter by REPLACING the notebook's binding, so a launch
    carrying a one-key `SUPERSEDES_SETS` mapping drops every other key the notebook
    declared and each of those becomes undeclared - refused at the same freeze the fix
    was meant to clear, after the same fit. Measured on `us_equities_panel` 2026-09-14:
    `07_gbm` owes six entries and five other notebooks owe two each, so following the
    one-key lines literally leaves every one of them carrying a single key.
    """

    def test_the_entries_land_in_one_mapping(self) -> None:
        parameters = _checker.launch_parameters(
            _findings(
                ("SUPERSEDES_SETS", "gbm-1d", "464646b3bd65", "behind"),
                ("SUPERSEDES_SETS", "gbm-1d-diagnostics", "30766ca63471", "behind"),
                ("SUPERSEDES_SETS", "gbm-5d", "", "undeclared"),
            )
        )
        assert len(parameters) == 1
        mapping = json.loads(parameters[0].split(":json=", 1)[1].strip("'"))
        assert mapping == {
            "gbm-1d": "live",
            "gbm-1d-diagnostics": "live",
            "gbm-5d": "live",
        }

    def test_a_live_entry_is_carried_too(self) -> None:
        # 中文说明
        # 从映射中删去这个条目，就会使它在下次运行时变成未声明状态。
        """Dropping it from the mapping is what makes it undeclared on the next run."""
        parameters = _checker.launch_parameters(
            _findings(
                ("SUPERSEDES_SETS", "gbm-1d", "464646b3bd65", "behind"),
                ("SUPERSEDES_SETS", "gbm-21d", "8957551a2b6b", "live"),
            )
        )
        mapping = json.loads(parameters[0].split(":json=", 1)[1].strip("'"))
        assert set(mapping) == {"gbm-1d", "gbm-21d"}

    def test_a_scalar_declaration_takes_the_scalar_form(self) -> None:
        # 中文说明
        # `SUPERSEDES_POPULATION` 本身是一个字符串，而映射形式会注入一个 dict。
        """`SUPERSEDES_POPULATION` is a bare string; the mapping form injects a dict."""
        parameters = _checker.launch_parameters(
            _findings(("SUPERSEDES_POPULATION", None, "1ce92c9f8dc0", "behind"))
        )
        assert parameters == ["SUPERSEDES_POPULATION=live"]

    def test_the_two_forms_compose_in_one_launch(self) -> None:
        # 中文说明
        # `07_gbm` 同时声明了这两种参数，因此很容易用错传参形式。
        """`07_gbm` declares both, which is where getting the form wrong is easy."""
        parameters = _checker.launch_parameters(
            _findings(
                ("SUPERSEDES_POPULATION", None, "1ce92c9f8dc0", "behind"),
                ("SUPERSEDES_SETS", "gbm-1d", "464646b3bd65", "behind"),
            )
        )
        line = _checker.launch_line("us_equities_panel", "07_gbm.py", parameters)
        assert line.strip().startswith("nb-run.sh us_equities_panel 07_gbm ")
        assert "SUPERSEDES_POPULATION=live" in line
        assert "SUPERSEDES_SETS:json=" in line
        assert "SUPERSEDES_POPULATION:json=" not in line

    def test_the_causal_declaration_is_left_out(self) -> None:
        # 中文说明
        # `causal_supersedes` 从不提供这个哨兵值，因此在提示中列出该声明会误导读者。
        """`causal_supersedes` never offers the sentinel, so naming it would misdirect."""
        parameters = _checker.launch_parameters(
            _findings(
                (_checker._CAUSAL_NAME, "fwd_ret_1m", "96b84e61bab8", "behind"),
                ("SUPERSEDES_SETS", "gbm-1d", "464646b3bd65", "behind"),
            )
        )
        assert parameters == ['SUPERSEDES_SETS:json=\'{"gbm-1d": "live"}\'']

    def test_an_unresolved_finding_is_left_out(self) -> None:
        # 中文说明
        # 检查器不知道该笔记本声明了什么，因此无法给出相应的启动参数。
        """The checker does not know what that notebook declares, so it cannot say."""
        assert (
            _checker.launch_parameters(
                _findings(("SUPERSEDES_SETS", "gbm-1d", "464646b3bd65", "unresolved"))
            )
            == []
        )


class TestEveryRefusalPathSaysWhatToType:
    # 中文说明
    # 在上一层的执行路径中，中止运行链却不打印命令，正是这次改动要修复的问题：
    # 读者知道哪里出了错，却不知道该运行什么。
    #
    # 检查结果由测试直接提供，而不是从当前注册表读取。如果读取注册表，
    # 这些测试就只有在 `us_equities_panel` 恰好有声明需要修复时才能通过。因此，一旦修好
    # 声明，测试就会失败，更糟的是，它可能什么也没验证就通过了。
    """A path that stops a chain and prints no command is the failure this change exists
    to fix, one level up: the reader is told what is wrong and not what to run.

    The findings are supplied rather than read from the live registry. Reading it would
    make these pass only while `us_equities_panel` happens to owe something, so fixing the
    declarations would break the test or, worse, leave it passing vacuously.
    """

    FINDINGS = [
        _checker.Finding(
            "us_equities_panel",
            "07_gbm.py",
            "464646b3bd65",
            "behind",
            "one generation behind",
            "SUPERSEDES_SETS",
            "live",
            "gbm-1d",
        ),
        _checker.Finding(
            "us_equities_panel",
            "07_gbm.py",
            "",
            "undeclared",
            "no declaration names it",
            "SUPERSEDES_SETS",
            "live",
            "gbm-5d",
        ),
    ]

    def _stderr(self, monkeypatch, *argv: str, findings=None) -> str:
        import contextlib
        import io

        monkeypatch.setattr(
            _checker, "check_all", lambda **_: list(self.FINDINGS if findings is None else findings)
        )
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer), contextlib.redirect_stdout(io.StringIO()):
            _checker.main(["--case-study", "us_equities_panel", *argv])
        return buffer.getvalue()

    def test_the_plain_refusal_prints_the_commands_once(self, monkeypatch) -> None:
        output = self._stderr(monkeypatch)
        assert output.count("The launch each of these needs") == 1
        assert "nb-run.sh us_equities_panel 07_gbm " in output

    def test_require_declarations_prints_them_before_it_returns(self, monkeypatch) -> None:
        # 中文说明
        # 这条路径在进入处理被拒字面量的代码块之前就返回了，因此过去连一条命令也不会打印。
        """It returns above the refused-literal block, so it used to print none at all."""
        output = self._stderr(monkeypatch, "--require-declarations")
        assert "nb-run.sh us_equities_panel 07_gbm " in output
        assert "Refusing because --require-declarations was passed." in output

    def test_allow_stale_still_prints_them(self, monkeypatch) -> None:
        output = self._stderr(monkeypatch, "--allow-stale-supersedes")
        assert output.count("The launch each of these needs") == 1

    def test_the_undeclared_only_warning_prints_them(self, monkeypatch) -> None:
        # 中文说明
        # 这条警告不会阻止任何运行，而此时按提示处理的成本恰好很低。
        """It refuses nothing, which is exactly when acting on it is cheap."""
        undeclared_only = [f for f in self.FINDINGS if f.status == "undeclared"]
        output = self._stderr(monkeypatch, findings=undeclared_only)
        assert "nb-run.sh us_equities_panel 07_gbm " in output

    def test_the_command_carries_both_entries(self, monkeypatch) -> None:
        # 中文说明
        # 一个条目落后，一个条目未声明，两个键都放在同一个映射中。
        """One behind and one undeclared entry, one mapping, both keys."""
        output = self._stderr(monkeypatch)
        # 针对单条检查结果的修复提示也会提到 nb-run.sh，因此要匹配命令本身。
        line = next(x for x in output.splitlines() if x.strip().startswith("nb-run.sh "))
        mapping = json.loads(line.split(":json=", 1)[1].strip("'"))
        assert mapping == {"gbm-1d": "live", "gbm-5d": "live"}

    def test_no_command_is_offered_for_an_unattributed_generation(self) -> None:
        # 中文说明
        # `_undeclared_heads` 无法确定由哪个笔记本冻结某个代次时，会写入 "-"。
        """`_undeclared_heads` writes "-" when it cannot say which notebook freezes one."""
        import io

        finding = _checker.Finding(
            "us_equities_panel",
            _checker._UNATTRIBUTED,
            "",
            "undeclared",
            "detail",
            "SUPERSEDES_SETS",
            "live",
            "orphan-set-v1",
        )
        buffer = io.StringIO()
        _checker._print_launch_lines([finding], buffer)
        assert buffer.getvalue() == ""
