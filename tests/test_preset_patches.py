# 中文说明
# `_patch_presets_for_testing` 写入预设副本的内容。
#
# 在需要缩短 PatchTST 的窗口之前，覆盖表一直是扁平的，而 `lookback` 位于 `params` 内部。浅层 `dict.update` 会替换整个配置块，连同 `architecture` 一起替换。`deep_learning.py` 按键读取 `architecture` 时没有设置默认值。这样生成的网络就会与预设指定的网络不同。程序不会抛出任何异常，只会在这次运行中拟合另一个网络。
"""What `_patch_presets_for_testing` writes into a copied preset.

The table was flat until PatchTST needed its window cut, and `lookback` lives
inside `params`. A shallow `dict.update` would have replaced the whole block -
`architecture` included, which `deep_learning.py` subscripts without a default -
and produced a network that is not the one the preset names. Nothing would have
raised; the run would simply have been fitting something else.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tests.preset_patches import (
    _TEST_PRESET_PATCHES,
    _patch_presets_for_testing,
    _spread,
    _trim_label_configs,
)


def _write(config_dir: Path, model_type: str, preset: dict) -> Path:
    model_dir = config_dir / model_type
    model_dir.mkdir(parents=True)
    path = model_dir / f"{model_type}.yaml"
    path.write_text(yaml.safe_dump(preset))
    return path


class TestNestedParams:
    def test_a_params_override_merges_and_keeps_its_siblings(self, tmp_path):
        path = _write(
            tmp_path,
            "patchtst",
            {
                "batch_size": 2048,
                "n_epochs": 100,
                "params": {
                    "architecture": "patchtst",
                    "d_model": 64,
                    "lookback": 60,
                    "n_heads": 4,
                    "patch_size": 16,
                },
            },
        )
        _patch_presets_for_testing(tmp_path)
        written = yaml.safe_load(path.read_text())

        assert written["params"]["lookback"] == 24
        assert written["params"] == {
            "architecture": "patchtst",
            "d_model": 64,
            "lookback": 24,
            "n_heads": 4,
            "patch_size": 16,
        }
        assert written["n_epochs"] == 2
        assert written["batch_size"] == 2048, "the batch is a production number and is not patched"

    def test_a_flat_entry_leaves_params_untouched(self, tmp_path):
        # 中文说明
        # nlinear 没有声明 `params` 覆盖项，因此必须完整保留其参数块。
        """nlinear declares no `params` override, so its block must survive whole."""
        params = {"architecture": "nlinear", "dropout": 0.1, "lookback": 60}
        path = _write(tmp_path, "nlinear", {"n_epochs": 100, "params": dict(params)})
        _patch_presets_for_testing(tmp_path)
        written = yaml.safe_load(path.read_text())

        assert written["params"] == params
        assert written["n_epochs"] == 2


class TestTableShape:
    def test_every_params_override_is_a_dict(self):
        # 中文说明
        # 如果给 `params` 指定标量，本应与它合并的整个参数块就会被悄然替换。
        """A scalar under `params` would silently replace the block it merges into."""
        for model_type, overrides in _TEST_PRESET_PATCHES.items():
            nested = overrides.get("params")
            assert nested is None or isinstance(nested, dict), model_type

    def test_no_entry_patches_architecture(self):
        # 中文说明
        # 补丁程序用于减少工作量。改为指定另一个网络不属于这项工作。
        """The patcher reduces a workload. Naming a different network is not that."""
        for model_type, overrides in _TEST_PRESET_PATCHES.items():
            assert "architecture" not in (overrides.get("params") or {}), model_type


class TestTheTrimSpansTheMenu:
    # 中文说明
    # `_trim_label_configs` 会从参与参数扫描的模型族配置菜单中排除哪些配置。
    #
    # 训练菜单按参数路径排列。线性模型族从 ``ols`` 开始，经过惩罚强度逐步增大的岭回归和套索回归配置，一直到 ``enet_f0.85``。gbm 族则从默认配置开始，逐步增加叶节点数。如果沿这条路径截取两个配置，取开头两项就一定会留下两个无法区分的配置，而测试夹具整整一年都在取这两项。加密资产的 ``fwd_ret_8h`` 菜单有 28 个配置，CI 比较的却是 ``ols`` 和 ``ridge_a0.001``。如此小的惩罚强度不会改变预测值的排序，因此两者的秩 IC 在登记库保存的每一位数字上都相同。
    """What `_trim_label_configs` keeps out of a sweep family's menu.

    A training menu is a path: the linear family runs from ``ols`` through rising
    ridge and lasso penalties out to ``enet_f0.85``, and the gbm family from a
    default through wider leaf counts. The head of that path is the one two-config
    slice guaranteed to keep configurations that cannot be told apart, and the
    fixture took it for a year - crypto's ``fwd_ret_8h`` menu is 28 long and CI
    compared ``ols`` against ``ridge_a0.001``, whose rank IC agrees to every digit
    the registry stores because a penalty that small does not reorder predictions.
    """

    def _menu(self, tmp_path: Path, family: str, names: list[str]) -> Path:
        training = tmp_path / "training"
        training.mkdir(parents=True)
        path = training / "fwd_ret_8h.yaml"
        path.write_text(yaml.safe_dump({family: [{"name": n} for n in names]}))
        return path

    def test_the_kept_configs_are_the_ends_of_the_menu(self, tmp_path):
        path = self._menu(tmp_path, "linear", [f"c{i}" for i in range(28)])
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["linear"]]
        assert kept == ["c0", "c27"]

    def test_the_head_two_are_not_what_survives(self, tmp_path):
        # 中文说明
        # 这里修正的回归问题是在实际的加密资产菜单上取 `configs[:2]`。
        """The regression this replaced: `configs[:2]` on the real crypto menu."""
        names = ["ols", "ridge_a0.001", "ridge_a0.01", "lasso_f0.015", "enet_f0.85"]
        path = self._menu(tmp_path, "linear", names)
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["linear"]]
        assert kept == ["ols", "enet_f0.85"]
        assert "ridge_a0.001" not in kept

    def test_a_menu_no_longer_than_the_budget_is_left_alone(self, tmp_path):
        path = self._menu(tmp_path, "gbm", ["default_mse", "leaves_63_huber"])
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["gbm"]]
        assert kept == ["default_mse", "leaves_63_huber"]

    def test_an_untrimmed_family_keeps_every_config(self, tmp_path):
        # 中文说明
        # 深度学习配置各自对应专用笔记本，因此不受配置数量上限约束。
        """DL configs map to dedicated notebooks, so the budget does not apply."""
        path = self._menu(tmp_path, "deep_learning", ["lstm", "tcn", "nlinear", "patchtst"])
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["deep_learning"]]
        assert len(kept) == 4

    def test_the_spread_is_evenly_spaced_for_any_budget(self):
        assert _spread(list(range(9)), 3) == [0, 4, 8]
        assert _spread(list(range(9)), 1) == [0]
        assert _spread([7], 2) == [7]
