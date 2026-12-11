from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from case_studies.us_firm_characteristics.research_workflow import (
    causal_estimand_labels,
    model_request_catalog,
    model_requests,
    open_study,
)


def test_open_study_writes_canonical_results_to_output_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output_root = tmp_path / "production"
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(output_root))

    study = open_study(
        execution_tier="canonical",
        workspace=tmp_path / "fallback",
    )

    assert study.root == output_root / "us_firm_characteristics"
    assert study.output_root == output_root
    assert study.root != study.release_case_root
    assert (study.root / "run_log" / "registry.db").is_file()
    assert (study.root / "config").is_dir()
    # 这里不检查 `labels/` 和 `features/`。只有发布目录树中已有相应的生成目录，`create_experiment` 才会复制它。这些目录被 Git 忽略，只存在于为本案例配置好的工作树中，其他工作树和所有全新克隆中都没有。如果断言这些目录存在，测试能否通过就取决于工作副本碰巧是如何搭建的，检验不到 `open_study` 实际保证的行为：可写根目录就是输出目录，并且有自己的注册表和配置。


def test_ipca_requests_share_the_case_runtime_contract() -> None:
    calls: list[dict[str, Any]] = []

    class RecordingStudy:
        def model(self, **kwargs):
            calls.append(kwargs)
            return kwargs

    catalog = pl.DataFrame(
        [{"family": "latent_factors", "label": "fwd_ret_1m", "config_name": "ipca"}]
    )

    requests = model_requests(
        RecordingStudy(),
        catalog,
        execution_tier="preview",
        preview_reductions={"folds": [0]},
    )

    assert requests == (calls[0],)
    assert calls[0]["overrides"] == {"device": "cpu", "fold_workers": 4}
    assert calls[0]["preview_reductions"] == {"folds": [0]}


class _StubLabels:
    # 中文说明
    # 回答因果筛选器向研究对象查询的唯一问题。
    """Answer the one question the causal filter asks of a study."""

    def __init__(self, tasks: dict[str, str]) -> None:
        self._tasks = tasks

    def get(self, name: str):
        task = self._tasks[name]
        return SimpleNamespace(definition=SimpleNamespace(task_type=task))


class _StubStudy:
    def __init__(self, tasks: dict[str, str]) -> None:
        self.labels = _StubLabels(tasks)


def test_causal_estimands_keep_continuous_labels_and_name_what_they_drop(capsys) -> None:
    study = _StubStudy(
        {
            "fwd_ret_1m": "regression",
            "fwd_ret_1m_win": "regression",
            "fwd_class_1m": "classification",
        }
    )

    kept = causal_estimand_labels(study, ("fwd_ret_1m", "fwd_ret_1m_win", "fwd_class_1m"))

    # DML 的干扰项模型和结果模型都是回归模型，因此类别目标会被算成一个没有意义的数值。本测试防止的是丢弃这类目标却不给出提示。
    assert kept == ("fwd_ret_1m", "fwd_ret_1m_win")
    assert "fwd_class_1m" in capsys.readouterr().out


def test_causal_estimands_raise_rather_than_return_an_empty_set() -> None:
    study = _StubStudy({"fwd_class_1m": "classification"})

    with pytest.raises(ValueError, match="no continuous label"):
        causal_estimand_labels(study, ("fwd_class_1m",))


def test_an_empty_label_selection_asks_for_nothing_not_for_everything() -> None:
    # `config_names` 一直通过 `is not None` 将空选择解释为“一个也不选”，而 `labels` 以前却通过 `labels or declared_labels()` 将其解释为“全部选中”。这两个参数在同一个函数签名中仅相差一行。现在，明确请求零个标签会引发异常，不会再悄无声息地返回已发布的全部条目。
    with pytest.raises(ValueError, match="no declared requests"):
        model_request_catalog("linear", labels=[])

    assert model_request_catalog("linear", labels=None).height > 0
