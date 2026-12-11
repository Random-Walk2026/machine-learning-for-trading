# 中文说明
# 留出集笔记本中的 REPLACE_HOLDOUT 开关用于授权删除已登记的结果。
#
# Papermill 将原始参数（`-r`，在 nb-run 中写作 `NAME=value`）作为字符串注入。对于带类型的参数
# （`-p`，在 nb-run 中写作 `NAME:=value`），只要写法与 `True`/`False` 不完全一致，也会作为字符串注入。
# 这两种字符串在布尔判断中都为真，因此 `not REPLACE_HOLDOUT` 曾将 "False" 解读为授权。
"""The holdout notebooks' REPLACE_HOLDOUT switch authorizes deleting registered results.

Papermill injects a raw parameter (`-r`, nb-run's `NAME=value`) as a string, and a typed one
(`-p`, nb-run's `NAME:=value`) as a string too when it is not spelled exactly `True`/`False`.
Either string is truthy, so `not REPLACE_HOLDOUT` read "False" as authorization.
"""

from __future__ import annotations

import pytest
from papermill.cli import _resolve_type
from papermill.translators import PythonTranslator

from case_studies.utils.notebook_contracts import require_bool_parameter


def _injected(value: object) -> object:
    # 中文说明
    # 按笔记本的执行方式，运行 papermill 为该值写出的参数单元格。
    """Execute the parameters cell papermill writes for this value, as the notebook would."""
    namespace: dict[str, object] = {}
    exec(PythonTranslator.codify({"REPLACE_HOLDOUT": value}), namespace)
    return namespace["REPLACE_HOLDOUT"]


@pytest.mark.parametrize(
    "injected",
    [
        pytest.param(_injected("False"), id="raw REPLACE_HOLDOUT=False"),
        pytest.param(_injected(_resolve_type("false")), id="typed REPLACE_HOLDOUT:=false"),
    ],
)
def test_a_string_false_is_refused_rather_than_read_as_authorization(injected: object) -> None:
    assert injected  # 缺陷在于传入 `not REPLACE_HOLDOUT` 的字符串在布尔判断中为真
    with pytest.raises(TypeError, match="REPLACE_HOLDOUT must be True or False"):
        require_bool_parameter("REPLACE_HOLDOUT", injected)


@pytest.mark.parametrize("spelling", ["True", "False"])
def test_a_typed_bool_passes_through_unchanged(spelling: str) -> None:
    value = _injected(_resolve_type(spelling))
    assert require_bool_parameter("REPLACE_HOLDOUT", value) is (spelling == "True")
