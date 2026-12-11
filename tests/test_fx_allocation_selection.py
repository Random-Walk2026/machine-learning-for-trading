# 中文说明
# 筛选外汇配置方案时，每个模型配置保留一个基准结果。
"""FX allocation selection keeps one baseline result per model configuration."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import pytest

from case_studies.utils.backtest_presets import EngineBacktestConfig

NOTEBOOK = Path("case_studies/fx_pairs/14_portfolio_management.py")


class _Result:
    def __init__(
        self,
        result_hash: str,
        *,
        label: str,
        family: str,
        config_name: str,
        prediction_hash: str,
        top_k: int,
    ) -> None:
        self.hash = result_hash
        self._lineage = {
            "training_spec": {
                "label": label,
                "family": family,
                "config_name": config_name,
            }
        }
        self._prediction_hash = prediction_hash
        self._spec = {"strategy": {"signal": {"method": "equal_weight_top_k", "top_k": top_k}}}

    def lineage(self) -> dict[str, Any]:
        return self._lineage

    def registry_record(self) -> dict[str, str]:
        return {"prediction_hash": self._prediction_hash}

    def spec(self) -> dict[str, Any]:
        return self._spec


def _selection_functions() -> dict[str, Any]:
    tree = ast.parse(NOTEBOOK.read_text())
    names = {
        "_resolve_baseline_scope",
        "_scope_baseline_labels",
        "_non_allocation_projection",
        "_result_config",
        "_select_configuration_survivors",
        "_baseline_top_k",
    }
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace: dict[str, Any] = {
        "Iterable": list,
        "BacktestResult": _Result,
        "deepcopy": copy.deepcopy,
        "EngineBacktestConfig": EngineBacktestConfig,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def test_a_scoped_preview_can_read_the_canonical_baseline() -> None:
    resolve = _selection_functions()["_resolve_baseline_scope"]

    assert resolve("fx_pairs:preflight", None) == "fx_pairs:preflight"
    assert resolve("fx_pairs:preflight", "") == ""


def test_a_scoped_run_iterates_only_the_labels_its_catalog_holds() -> None:
    # 中文说明
    # 标准基准包含所有标签，缩小范围后的运行只包含一个标签。
    """The canonical baseline carries every label; a narrowed run holds one."""
    scope = _selection_functions()["_scope_baseline_labels"]
    every = ["fwd_ret_1d", "fwd_ret_5d", "fwd_ret_21d"]

    assert scope(every, ["fwd_ret_5d"], "fx_pairs:partial") == ["fwd_ret_5d"]


def test_an_unscoped_run_is_never_narrowed() -> None:
    # 中文说明
    # 缩小标准执行路径的范围，会掩盖其校验本应报告的标签不一致问题。
    #
    # 在此函数运行之前，调用方会检查基准标签与目录标签是否完全一致，发现差异时必须由这项检查报错。如果在这里悄悄取交集，本来因覆盖不全而应当失败的运行就会缩小范围并通过检查。
    """Narrowing the canonical path would hide the disagreement its guard reports.

    The caller checks baseline labels against catalog labels for equality before this
    runs, and that check is the one that must fire. Silently intersecting here would
    turn a real coverage failure into a smaller, passing run.
    """
    scope = _selection_functions()["_scope_baseline_labels"]
    every = ["fwd_ret_1d", "fwd_ret_5d", "fwd_ret_21d"]

    assert scope(every, ["fwd_ret_5d"], "") == every


def test_a_scoped_run_sharing_no_label_with_the_baseline_is_refused() -> None:
    # 中文说明
    # 返回空列表会让配置循环不执行任何操作，也不给出提示。
    """Returning an empty list would make the allocation loop silently do nothing."""
    scope = _selection_functions()["_scope_baseline_labels"]

    with pytest.raises(RuntimeError, match="none of the catalog's labels"):
        scope(["fwd_ret_1d"], ["fwd_ret_60m"], "fx_pairs:partial")


def test_a_worktree_path_does_not_make_an_allocation_differ_from_its_baseline() -> None:
    # 中文说明
    # `preset_path` 是本机的绝对路径，绝不能参与比较。
    #
    # 正因如此，`_HASH_EXCLUDED_METADATA` 将它排除在标识哈希的计算之外。如果比较这个路径，只要注册基准与运行配置方案使用的是不同的检出目录，笔记本就会拒绝本应配对的结果。两个笔记本分别从两个工作树运行时，通常就属于这种情况。
    """`preset_path` is an absolute machine path and must never be compared.

    It is excluded from the identity hash by `_HASH_EXCLUDED_METADATA` for exactly
    this reason. Comparing it makes the notebook refuse its own siblings whenever the
    baseline was registered from a different checkout than the allocation run, which
    is the ordinary case when two notebooks run from two worktrees.
    """
    project = _selection_functions()["_non_allocation_projection"]

    def spec(preset: str) -> dict[str, Any]:
        return {
            "strategy": {"signal": {"top_k": 5}, "allocation": {"method": "inverse_vol"}},
            "backtest_config": {"metadata": {"chapter": 19, "preset_path": preset}},
        }

    from_fx13 = project(spec("/home/stefan/ml4t/public-fx13/config/base.yaml"), drop_prices=False)
    from_fx14 = project(spec("/home/stefan/ml4t/public-fx14/config/base.yaml"), drop_prices=False)

    assert from_fx13 == from_fx14


def test_the_projection_still_sees_a_real_strategy_change() -> None:
    # 中文说明
    # 排除来源信息后，检查仍须能在策略确有变化时报告失败。
    """Dropping provenance must not make the check unable to fail."""
    project = _selection_functions()["_non_allocation_projection"]

    def spec(top_k: int) -> dict[str, Any]:
        return {
            "strategy": {"signal": {"top_k": top_k}, "allocation": {"method": "inverse_vol"}},
            "backtest_config": {"metadata": {"chapter": 19, "preset_path": "/a/base.yaml"}},
        }

    assert project(spec(5), drop_prices=False) != project(spec(10), drop_prices=False)


@pytest.mark.skipif(EngineBacktestConfig is None, reason="ml4t.backtest is not installed")
def test_an_engine_version_does_not_make_an_allocation_differ_from_its_baseline() -> None:
    # 中文说明
    # 数据模式将字段显式列出，不应被判定为策略发生了变化。
    #
    # `ml4t-backtest` 从 0.1.3 到 0.1.6 新增了 `account.lock_notional_update_mode` 和 `position_sizing.share_rounding`，两者此前都是隐式默认设置。所有 fx_pairs 信号记录都早于这两个字段，因此在没有往返转换时，2026-09-12 之后计算出的每条配置记录都会拒绝自身的基准，并在提示中列出这两个字段。
    """A field the schema made explicit must not read as a strategy change.

    `ml4t-backtest` 0.1.3 to 0.1.6 added `account.lock_notional_update_mode` and
    `position_sizing.share_rounding`, both previously implicit defaults. Every fx_pairs
    signal row predates them, so without the round-trip every allocation row computed
    after 2026-09-12 refused its own baseline with a message naming those two fields.
    """
    project = _selection_functions()["_non_allocation_projection"]

    baseline = {
        "strategy": {"signal": {"top_k": 5}},
        "backtest_config": {"metadata": {"chapter": 19, "preset_path": "/a/base.yaml"}},
    }
    allocation = {
        "strategy": {"signal": {"top_k": 5}, "allocation": {"method": "inverse_vol"}},
        "backtest_config": {
            "metadata": {"chapter": 19, "preset_path": "/b/base.yaml"},
            "account": {"lock_notional_update_mode": "position_legs"},
            "position_sizing": {"share_rounding": "nearest"},
        },
    }

    assert project(allocation, drop_prices=False) == project(baseline, drop_prices=False)


@pytest.mark.skipif(EngineBacktestConfig is None, reason="ml4t.backtest is not installed")
def test_the_projection_still_sees_a_moved_account_setting() -> None:
    # 中文说明
    # 用同一套字段表示双方时，仍须能识别账户设置的差异。
    #
    # 往返转换允许某个字段只在一侧缺失。这项检查要发现的是双方都有同一字段、取值却不同的情况，而这里要检查的字段与允许缺失的两个字段位于同一配置块中。
    """Stating both sides in one vocabulary must not make the account unreadable.

    The round-trip forgives a field that is absent on one side. A field that is present
    on both and disagrees is the case the check exists for, and it is in the same block
    as the two fields being forgiven.
    """
    project = _selection_functions()["_non_allocation_projection"]

    def spec(allow_short: bool) -> dict[str, Any]:
        return {
            "strategy": {"signal": {"top_k": 5}, "allocation": {"method": "inverse_vol"}},
            "backtest_config": {
                "metadata": {"chapter": 19, "preset_path": "/a/base.yaml"},
                "account": {"allow_short_selling": allow_short},
            },
        }

    assert project(spec(True), drop_prices=False) != project(spec(False), drop_prices=False)


def test_selection_keeps_the_best_checkpoint_and_mapping_per_configuration() -> None:
    functions = _selection_functions()
    best_a = _Result(
        "bt-a-best",
        label="fwd_ret_1d",
        family="tcn",
        config_name="base",
        prediction_hash="p-a-best",
        top_k=5,
    )
    worse_a = _Result(
        "bt-a-worse",
        label="fwd_ret_1d",
        family="tcn",
        config_name="base",
        prediction_hash="p-a-worse",
        top_k=10,
    )
    best_b = _Result(
        "bt-b-best",
        label="fwd_ret_1d",
        family="linear",
        config_name="ridge",
        prediction_hash="p-b-best",
        top_k=15,
    )

    selected = functions["_select_configuration_survivors"]([best_a, worse_a, best_b], 2)

    assert [result.registry_record()["prediction_hash"] for result in selected] == [
        "p-a-best",
        "p-b-best",
    ]
    assert [functions["_baseline_top_k"](result) for result in selected] == [5, 15]
