# 中文说明
# 即使笔记本设置了忽略所有警告的过滤器，库的诊断信息也必须能传达给读者。
#
# 仍有 175 个文件在导入时调用 `warnings.filterwarnings("ignore")`，因此，如果检查只通过
# `warnings.warn` 报告问题，无论检查是否触发，阅读已执行笔记本的人都看不到任何提示。
# `warn_the_reader` 会通过两个渠道发出提示。这些测试复现了笔记本的实际运行条件，
# 即已设置忽略所有警告的过滤器。`pytest.warns` 无法检验这种情形，
# 因为它会设置自己的过滤器。
"""A library diagnostic must survive the blanket filter the notebook installs.

175 files still call `warnings.filterwarnings("ignore")` at import, so a guard written on
`warnings.warn` alone reports nothing to the person reading the executed notebook whether or
not it fired. `warn_the_reader` emits on both channels. These tests run the condition the
NOTEBOOK runs under - the blanket filter installed - which is the thing `pytest.warns`
cannot see, because it installs a filter of its own.
"""

from __future__ import annotations

import warnings

import pytest

from case_studies.utils.warning_policy import reset_reader_warnings, warn_the_reader


@pytest.fixture(autouse=True)
def _forget_previous_reports():
    reset_reader_warnings()
    yield
    reset_reader_warnings()


class TestItSurvivesTheBlanketFilter:
    def test_the_printed_line_lands_even_under_a_bare_ignore(self, capsys):
        # 中文说明
        # 要验证的正是这一点。在这里，谁也看不到 `warnings.warn` 发出的警告，但读者能看到打印输出。
        """The whole point. `warnings.warn` here reaches nobody; the print does."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            warn_the_reader("the panel cannot price 3 symbols", source="check_universe")
        out = capsys.readouterr().out
        assert "  WARN check_universe: the panel cannot price 3 symbols" in out

    def test_the_warning_still_fires_for_a_library_caller(self):
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            warn_the_reader("something", source="fn")
        assert len(raised) == 1
        assert "something" in str(raised[0].message)

    def test_the_category_reaches_the_caller(self):
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            warn_the_reader("degraded", source="fn", category=RuntimeWarning)
        assert raised[0].category is RuntimeWarning

    def test_the_default_category_is_userwarning(self):
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            warn_the_reader("plain", source="fn")
        assert raised[0].category is UserWarning


class TestDeduplication:
    def test_a_repeat_prints_once(self, capsys):
        assert warn_the_reader("same condition", source="fn") is True
        assert warn_the_reader("same condition", source="fn") is False
        assert capsys.readouterr().out.count("WARN fn:") == 1

    def test_the_key_decides_what_counts_as_a_repeat(self, capsys):
        # 中文说明
        # 遍历各个方案时，每个方案都会调用一次函数，消息中的计数也随之变化。
        # 采用较粗粒度的去重键，就能把十二行输出合并为一行。
        """A sweep calls one function per scheme with a message carrying moving counts.
        A coarse key is what turns twelve lines into one."""
        for scheme in range(12):
            warn_the_reader(
                f"scheme {scheme}: 3 of 40 symbols unpriced",
                source="fn",
                key=("unpriced", "etfs", "fwd_ret_1d"),
            )
        assert capsys.readouterr().out.count("WARN fn:") == 1

    def test_without_a_key_a_moving_message_prints_every_time(self, capsys):
        for scheme in range(3):
            warn_the_reader(f"scheme {scheme}", source="fn")
        assert capsys.readouterr().out.count("WARN fn:") == 3

    def test_a_different_condition_still_prints(self, capsys):
        warn_the_reader("a", source="fn", key="first")
        warn_the_reader("b", source="fn", key="second")
        assert capsys.readouterr().out.count("WARN fn:") == 2

    def test_the_warning_is_not_deduplicated_with_the_print(self):
        # 中文说明
        # 测试可能在统计警告次数，抑制第二次警告会改变计数结果。
        """A test may be counting warnings; suppressing the second would change its answer."""
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            warn_the_reader("same", source="fn")
            warn_the_reader("same", source="fn")
        assert len(raised) == 2


class TestShape:
    def test_the_line_carries_the_source_and_a_two_space_indent(self, capsys):
        warn_the_reader("message text", source="some_function")
        assert capsys.readouterr().out == "  WARN some_function: message text\n"
