# 中文说明
# 笔记本要查找自己的拟合结果，就必须构造该结果注册时使用的标识。
#
# ``run_dl_cv`` 通过 ``sequence_identity_params``（位于 ``deep_learning.py``）构造每个注册标识，并将结果作为 ``extra_params`` 传给 ``build_training_spec``。笔记本要找到已有的拟合结果，无论是为了跳过重新拟合，还是为了在重新拟合后重建检查点曲线，都必须得到相同的 ``training_hash``。把构造函数的字段手工抄成字面量，就可能破坏这种一致性。``darts_forecasting.py`` 直接说明了后果：“只要有一个字段只出现在一方，查找就永远找不到注册记录。”
#
# 这种情况确实发生过，后果不只是缓存未命中、需要重新拟合。#620 将 ``device`` 纳入标识，而 ``etfs/09_dl_lstm`` 和 ``10_dl_tsmixer`` 在手写的查找字典中遗漏了它。训练按配置完成，结果以包含设备信息的哈希值注册，但训练后重建时什么也找不到。于是，运行已经付出了拟合的成本，却因“训练已完成，但已注册的检查点不完整”而终止。
#
# ``test_sequence_identity_roundtrip.py`` 明确规定了构造函数将哪些内容纳入标识，并明确说明它不检查调用处，因为把构造函数的结果与测试文件里抄写的内容比较，就等于拿该文件和自身比较。这里补上了另一半检查：测试直接读取笔记本，因此是笔记本的改动使测试通过。
#
# 检查的重点是参数来自哪个函数，而不是参数包含哪些字段。如果对字段列表作断言，每新增一个字段就要更新一次断言，只是把手工抄写造成的同一缺陷移到了外面一层。
"""A notebook that looks up its own fit has to build the identity the fit was registered under.

``run_dl_cv`` builds every registration identity through ``sequence_identity_params``
(``deep_learning.py``), and hands the result to ``build_training_spec`` as ``extra_params``. A
notebook that wants to find an existing fit - to skip a refit, or to rebuild a checkpoint curve
after one - has to arrive at the same ``training_hash``, and transcribing the builder's fields
into a literal is the way that stops being true. ``darts_forecasting.py`` states the consequence
directly: "any field in one and not the other means the lookup can never find the registration".

That happened, and the failure is not a cache miss costing a refit. #620 made ``device``
identity-bearing; ``etfs/09_dl_lstm`` and ``10_dl_tsmixer`` hand-wrote their lookup dicts without
it. The config trains, registers under the device-qualified hash, and the post-training rebuild
finds nothing - so the run dies with "Training completed but registered checkpoints are
incomplete" after paying for the fit.

``test_sequence_identity_roundtrip.py`` pins what the builder puts in the identity and says
explicitly that it does not check the call sites, because a test comparing the builder against a
transcription written in the test file would be comparing that file to itself. This is the other
half: it reads the notebooks, so it goes green because a notebook changed.

The check is which function the argument comes from rather than which fields it contains. Asserting
the field list would need updating every time one is added, which is the same transcription defect
one layer out.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BUILDER = "sequence_identity_params"
SPEC = "build_training_spec"


def _notebooks() -> list[Path]:
    # 中文说明
    # 既注册又查找序列模型拟合结果的案例研究笔记本。
    #
    # ``run_dl_cv`` 通过构造函数生成标识并注册结果，手工构造的查找则调用 ``build_training_spec``。只执行其中一项操作的笔记本没有两处标识可能相互冲突。
    """Case-study notebooks that both register sequence fits and look them up.

    ``run_dl_cv`` is what registers through the builder, and ``build_training_spec`` is what a
    hand-rolled lookup calls. A notebook doing only one of the two has no pair to disagree.
    """
    return [
        path
        for path in sorted(REPO.glob("case_studies/*/[0-9]*.py"))
        if "run_dl_cv" in (source := path.read_text(encoding="utf-8")) and SPEC in source
    ]


def _builder_names(tree: ast.Module) -> set[str]:
    # 中文说明
    # 模块中任何位置绑定到 ``sequence_identity_params`` 调用结果的名称。
    """Names bound to a ``sequence_identity_params`` call anywhere in the module."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) != BUILDER:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                bound.add(target.id)
    return bound


def _transcribed_lookups(path: Path) -> list[int]:
    # 中文说明
    # 所用标识并非来自构造函数的 ``build_training_spec`` 调用所在的行号。
    """Line numbers of ``build_training_spec`` calls whose identity is not the builder's."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bound = _builder_names(tree)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) != SPEC:
            continue
        for keyword in node.keywords:
            if keyword.arg != "extra_params":
                continue
            value = keyword.value
            if isinstance(value, ast.Call):
                called = value.func
                name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", None)
                if name == BUILDER:
                    continue
            elif isinstance(value, ast.Name) and value.id in bound:
                continue
            offenders.append(node.lineno)
    return offenders


@pytest.mark.parametrize("path", _notebooks(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_the_lookup_identity_comes_from_the_builder(path: Path) -> None:
    offenders = _transcribed_lookups(path)
    assert not offenders, (
        f"{path.relative_to(REPO)} builds a lookup spec at line(s) {offenders} without going "
        f"through {BUILDER}, so any identity-bearing field the builder adds - device, among "
        "others - is missing from the hash it queries and the lookup can never find the "
        "registration."
    )


def test_the_check_finds_a_transcribed_dict(tmp_path: Path) -> None:
    # 中文说明
    # 除了检查代码当前的写法，还要验证遇到本应拦截的写法时，这项检查确实会报错。
    """The guard fails on the shape it exists to catch, not only on the shape it has now."""
    path = tmp_path / "09_dl_example.py"
    path.write_text(
        "spec = build_training_spec('deep_learning', 'lstm', 'y', "
        "extra_params={'batch_size': 512})\n",
        encoding="utf-8",
    )
    assert _transcribed_lookups(path) == [1]


def test_a_name_bound_to_the_builder_passes(tmp_path: Path) -> None:
    path = tmp_path / "09_dl_example.py"
    path.write_text(
        "params = sequence_identity_params(cfg, device=d)\n"
        "spec = build_training_spec('deep_learning', 'lstm', 'y', extra_params=params)\n",
        encoding="utf-8",
    )
    assert _transcribed_lookups(path) == []
