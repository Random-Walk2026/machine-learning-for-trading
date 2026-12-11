# 中文说明
# 为原本会屏蔽所有警告的笔记本制定有针对性的警告策略。
#
# 笔记本导入时调用 `warnings.filterwarnings("ignore")` 会一概忽略警告。它滤掉第三方噪声的同时，也吞掉 `case_studies.*` 想向已执行笔记本的读者报告的每项诊断。此时 `warnings.warn` 已不能传递信息，依赖这一渠道的检查即便触发也不会有任何报告。
#
# 本模块只按名称屏蔽特定第三方警告，其余警告正常显示。为每项屏蔽规则记录加入时观察到的实际情况，让后续读者能区分测量依据与猜测。
"""Warning policy for notebooks that would otherwise silence every warning.

`warnings.filterwarnings("ignore")` at notebook import is a catch-all: it hides
third-party noise, and with it every diagnostic `case_studies.*` raises to reach
the person reading the executed notebook. `warnings.warn` is then not a channel,
and a guard written on it reports nothing whether or not it fired.

This module silences the third-party warnings by name and leaves everything else
audible. Each silenced entry records what was measured when it was added, so a
later reader can tell a measurement from a guess.
"""

from __future__ import annotations

import re
import warnings

# 这些是已执行笔记本中实际出现的第三方警告消息前缀。正则表达式从开头匹配且不区分大小写，这与 `filterwarnings` 的编译方式一致。类别有意保留为 `Warning`，因为 `arch` 的 DataScaleWarning 直接继承 `Warning` 而非 `UserWarning`，若将过滤器限定为 `UserWarning` 则捕获不到。
#
# 于 2026-09-12 统计三个未安装过滤器的案例（crypto_perps_funding、fx_pairs、us_equities_panel）已渲染的 `.ipynb`：来自 arch/univariate/base.py 的 DataScaleWarning 共 219 条，开头为“y is poorly scaled, ...”（y 的数值尺度不合适）。
_THIRD_PARTY_NOISE: tuple[str, ...] = (r"y is poorly scaled",)

# `filterwarnings` 会将 `module` 与调用 `warnings.warn` 的模块用点分隔的 `__name__` 匹配，且从开头锚定。末尾的分组可避免误匹配仅名称开头相同的其他包，例如 `case_studies_notes`。
_CASE_STUDIES_MODULE = r"case_studies(\.|$)"


def apply_notebook_warning_policy() -> None:
    # 中文说明
    # 屏蔽已知第三方噪声，正常显示 `case_studies.*` 的诊断。
    #
    # 可安全重复调用；用于替换笔记本开头未指定范围的 ``warnings.filterwarnings("ignore")``。
    """Silence known third-party noise, keep `case_studies.*` diagnostics audible.

    Safe to call more than once. Replaces a bare
    ``warnings.filterwarnings("ignore")`` at the top of a notebook.
    """
    for message in _THIRD_PARTY_NOISE:
        warnings.filterwarnings("ignore", message=message)
    # 最后添加，使它最先匹配，因为 `filterwarnings` 会在过滤器列表头部插入规则。否则，笔记本或第三方库后来加入的更宽泛忽略规则可能优先于此规则。
    warnings.filterwarnings("default", module=_CASE_STUDIES_MODULE)


def is_case_studies_module(module_name: str) -> bool:
    # 中文说明
    # 判断来自 `module_name` 的警告是否属于本策略应保留的类型。
    #
    # `module_name` 是以点分隔的导入路径，与 `warnings` 用来匹配过滤器 `module` 的值相同。将其暴露出来，测试就能核实模式，无需重复编写模式本身。
    """Whether a warning from `module_name` is one this policy keeps audible.

    `module_name` is a dotted import path, the same value `warnings` matches a
    filter's `module` against. Exposed so a test can assert the pattern without
    restating it.
    """
    return re.compile(_CASE_STUDIES_MODULE).match(module_name) is not None


# 记录已报告的诊断，以调用者传入的 `key` 为键。一次扫描会为每种方案各调用一次引擎函数，若同一个诊断打印十二份，就会淹没单元原本要展示的输出。
_REPORTED: set[object] = set()


def reset_reader_warnings() -> None:
    # 中文说明
    # 清空已报告的记录。供需要将同一条件触发两次的测试使用。
    """Forget what has been reported. For a test that runs the same condition twice."""
    _REPORTED.clear()


def warn_the_reader(
    message: str,
    *,
    source: str,
    key: object | None = None,
    category: type[Warning] = UserWarning,
    stacklevel: int = 3,
) -> bool:
    # 中文说明
    # 在两个渠道都发送诊断，并返回是否确实打印了文本。
    #
    # 单用 `warnings.warn` 无法触达阅读已执行笔记本的人。大部分回测笔记本导入时会调用 `warnings.filterwarnings("ignore")`，依赖 `warnings.warn` 的检查无论是否触发都没有可见输出；一个所有调用者都会关闭的渠道起不到通知作用。反过来，只打印也不能满足库调用者或测试，它们依赖 `pytest.warns` 与下游 `catch_warnings`。因此每次都使用两个渠道。
    #
    # 打印的文本为 `"  WARN <source>: <message>"`。两个空格的缩进和 `source` 前缀帮助读者在很长的输出单元里识别引擎诊断，并与笔记本自身的输出区分开。
    #
    # `key` 负责去重，默认取消息本身。如果消息已经包含区分不同事件所需的全部内容，这样即可；如果其中有随每次调用而变化的值，而希望每种条件只打印一行，可传入粒度更粗的键。
    #
    # `category` 原样传递。若调用者区分 `RuntimeWarning` 和 `UserWarning`，通常有测试依赖这个区别，读者关注它们的原因也不同。`stacklevel` 从本函数开始计算调用层级，因此原先使用 `stacklevel=2` 的调用者在这里应使用 3。
    #
    # 实际打印时返回 True，因重复而抑制打印时返回 False。无论是否打印，`warnings.warn` 都会触发，因为 `warnings` 自己会按来源位置记录是否报告过一次，而测试也可能统计警告次数。
    """Emit a diagnostic on both channels, and report whether the printed one fired.

    `warnings.warn` alone does not reach the person reading the executed notebook. Most
    backtest notebooks call `warnings.filterwarnings("ignore")` at import, so a guard
    written on `warnings.warn` reports nothing whether or not it fired - a channel every
    caller disables is not a channel. Printing alone does not reach a library caller or a
    test, which is what `pytest.warns` and a downstream `catch_warnings` are written
    against. So both, every time.

    The printed line is `"  WARN <source>: <message>"`. The two-space indent and the
    `source` prefix are what let a reader scanning a long rendered cell tell an engine
    diagnostic from the notebook's own output.

    `key` deduplicates. It defaults to the message, which is right when the message already
    carries everything that distinguishes one occurrence from another; pass something
    coarser when it carries a value that varies per call and you want one line per
    condition rather than one per call.

    `category` is passed through, because a caller that distinguishes a `RuntimeWarning`
    from a `UserWarning` has a test written against that distinction and a reader has a
    different reason to care. `stacklevel` counts from this function, so a caller that had
    `stacklevel=2` wants 3 here.

    Returns True when the printed line was emitted, False when it was suppressed as a
    repeat. `warnings.warn` fires either way, because `warnings` does its own
    once-per-location bookkeeping and a test may be counting.
    """
    warnings.warn(message, category, stacklevel=stacklevel)
    marker = message if key is None else key
    if marker in _REPORTED:
        return False
    _REPORTED.add(marker)
    print(f"  WARN {source}: {message}")
    return True
