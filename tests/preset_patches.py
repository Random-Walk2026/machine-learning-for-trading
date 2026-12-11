# 中文说明
# 仅用于测试的模型预设覆盖项。
#
# 此模块特意不导入 pytest，因为 tests/generate_intermediates.py 可独立运行（`uv run python tests/generate_intermediates.py`，无须安装 dev 可选依赖），并会导入此模块。tests/conftest.py 在 pytest 下运行时也会导入它。此前这张表有两个副本，内容逐渐出现了差异：一份得到修正后，另一份仍沿用旧值，也不会报错。
"""Test-only model preset overrides.

Deliberately free of a pytest import: tests/generate_intermediates.py runs
standalone (`uv run python tests/generate_intermediates.py`, no dev extra
required) and imports this module, as does tests/conftest.py under pytest.
Two copies of this table previously drifted - a fix landing in one left the
other on stale values with no error to signal it.
"""

from pathlib import Path

import yaml

# 按模型类型将覆盖项应用到预设 YAML 文件的副本。
# 目标是以最小的工作量同时测试训练循环和注册表。
_TEST_PRESET_PATCHES: dict[str, dict] = {
    "lgb": {"max_iterations": 2, "checkpoint_interval": 1},
    # 深度学习模型族：训练 2 轮，每轮保存一次检查点
    "lstm": {"n_epochs": 2, "checkpoint_interval": 1},
    "tsmixer": {"n_epochs": 2, "checkpoint_interval": 1},
    "tcn": {"n_epochs": 2, "checkpoint_interval": 1},
    "nlinear": {"n_epochs": 2, "checkpoint_interval": 1},
    # PatchTST 还要缩短回看窗口。它独立处理每个通道，因此编码器要处理 `batch_size x n_features` 条序列，在这个测试夹具的 nasdaq 面板上即为 2048 x 88 条，每条序列的计算开销取决于窗口长度。采用预设窗口长度 60 时，CPU 运行器无法在单个单元格的 600s 时限内完成两折拟合。按预设的 patch_size 16 和步长 8，长度为 24 的窗口可容纳两个分块。这是仍能测试分块操作而不至于退化为单个分块的最小窗口。研究边界改造时遗漏的正是这项缩减：在这个笔记本停止绑定该名称之前，`tests/overrides.yaml` 为它设置了 `LOOKBACK: 24`。预览模式的缩减设置也无法指定这个值，因为 `_SEQUENCE_PREVIEW_FIELDS` 是 {folds, max_symbols, max_train_sequences}。
    "patchtst": {"n_epochs": 2, "checkpoint_interval": 1, "params": {"lookback": 24}},
    # TabDL：训练 2 轮
    "tabm": {"n_epochs": 2, "checkpoint_interval": 1},
    # 潜在因子模型：训练 2 轮
    "cae": {"n_epochs": 2, "checkpoint_interval": 1},
    "sdf": {"n_epochs": 2, "checkpoint_interval": 1},
    "sae": {"n_epochs": 2, "checkpoint_interval": 1},
    # IPCA 的 ALS 在测试夹具的横截面上所需的迭代遍数远多于生产数据。在 sp500_equity_option_analytics 的 包含 21 项资产的面板上，K=2 时每折需要 259-693 遍，但无须为此覆盖 max_iter，因为锁定的 ml4t-models 构建版本将 max_iter 默认为 10,000，这条路径上也没有设置更低的上限。这里调高的是 factor_ridge/gamma_ridge：该测试夹具恰好处于 K=2/K=3 的可识别性边界，收敛情况对浮点运算路径十分敏感，以至于采用未正则化的默认值 1e-6 时，两台机器的收敛结果出现了可重复的差异（调整前后的实测结果见 tests/overrides.yaml 的 11b_ipca 条目）。引入正则化是为了改善数值条件，而非增加迭代预算。
    #
    # 此条目没有 n_epochs 或 checkpoint_interval，与上面八个条目有意不同。IPCA 在每折中用 ALS 拟合一次，只发布最终检查点，因此没有可缩减的训练轮数，也没有可设置的检查点间隔。另一个采用这种方式的模型 `pca` 在这里甚至没有条目。以前这两个键原样照搬自相邻的按轮训练的模型条目，将 checkpoint_interval 设为 1。潜在因子适配器会直接拒绝这一设置（latent_factors/adapter.py:236-239），因为这个值对这类模型没有意义，导致所有通过该适配器运行的 ipca 都在配置解析阶段失败。不要为了和上面的配置块保持形式一致而恢复这两个键。
    "ipca": {"factor_ridge": 1e-2, "gamma_ridge": 1e-2},
}


def _patch_presets_for_testing(config_dir: Path) -> None:
    # 中文说明
    # 修改预设 YAML 文件的副本，改用能减少测试计算量的参数值。
    """Patch copied preset YAMLs with reduced-workload values for testing."""
    for model_type, overrides in _TEST_PRESET_PATCHES.items():
        model_dir = config_dir / model_type
        if not model_dir.exists():
            continue
        for preset_path in model_dir.glob("*.yaml"):
            preset = yaml.safe_load(preset_path.read_text())
            if preset is None:
                continue
            # 对 `params` 采用合并而非整体替换：缩减某个架构参数的条目不得连带删除该配置块中的其他参数。
            nested = overrides.get("params")
            preset.update({k: v for k, v in overrides.items() if k != "params"})
            if nested:
                preset["params"] = {**(preset.get("params") or {}), **nested}
            with open(preset_path, "w") as f:
                yaml.dump(preset, f, default_flow_style=False)


# 训练菜单 YAML 文件中每个模型族的配置数上限（兼顾测试速度和覆盖面）。
# 仅适用于参数扫描配置同质的模型族（linear、gbm）。
# 不裁剪深度学习、TabDL、潜在因子和因果模型族，因为各项配置通常对应一个专用笔记本（如 09_dl_lstm、10_dl_tsmixer）。
_MAX_CONFIGS_PER_FAMILY = 2
_TRIM_FAMILIES = {"linear", "gbm"}


def _spread(configs: list, keep: int) -> list:
    # 中文说明
    # 按菜单原有顺序返回分布在整个菜单上的 ``keep`` 个配置。
    #
    # 不能直接取 ``configs[:keep]``。训练菜单按参数路径排列，从 ``ols``、``ridge_a0.001``、``ridge_a0.01``，... 一直到 ``enet_f0.85``。因此前两个配置的惩罚强度差异最小，取开头这一段必然会保留无法区分的配置。加密资产的 ``fwd_ret_8h`` 菜单有 28 个配置，只取前两项就只剩 ``ols`` 和 ``ridge_a0.001``。注册表记录的每项统计量在这两者之间都完全一致：秩 IC 取决于预测值的排序，而 0.001 的惩罚强度不会改变这个排序。这样一来，测试夹具中的模型比较就分不出高下，``11_ml_pipeline/07_case_study_insights`` 无法判定第一名，拒绝给出排名是正确的。正是这次拒绝导致 main 分支上的 ch11-12 运行失败。
    #
    # 从整个菜单中取样会保留 ``ols`` 和 ``enet_f0.85``。预算仍然是两个配置，但所选配置可以通过筛选规则区分。
    """The ``keep`` configs that span the menu, in menu order.

    Not ``configs[:keep]``. A training menu is written as a path - ``ols``,
    ``ridge_a0.001``, ``ridge_a0.01``, ... out to ``enet_f0.85`` - so its first two
    entries are the two whose penalty differs least, and the head is the one slice
    guaranteed to keep configurations that cannot be told apart. crypto's
    ``fwd_ret_8h`` menu is 28 long and the head-two trim left ``ols`` and
    ``ridge_a0.001``, which agree on every statistic the registry records: rank IC
    reads the ordering of the predictions, and a penalty of 0.001 does not reorder
    them. The fixture then had a model comparison with no distinguishable outcome,
    and ``11_ml_pipeline/07_case_study_insights`` was correct to refuse a rank one
    it could not resolve: that refusal is what failed ch11-12 on main.

    Spanning the menu keeps ``ols`` and ``enet_f0.85`` instead: the same two-config
    budget, spent on configurations a selection rule can separate.
    """
    if keep >= len(configs):
        return list(configs)
    if keep == 1:
        return [configs[0]]
    step = (len(configs) - 1) / (keep - 1)
    return [configs[round(i * step)] for i in range(keep)]


def _trim_label_configs(cs_config_dir: Path) -> None:
    # 中文说明
    # 裁剪训练菜单 YAML 文件，使每个参与参数扫描的模型族最多保留 _MAX_CONFIGS_PER_FAMILY 个配置。
    #
    # 菜单位于 ``config/training/fwd_*.yaml``。此函数的早期版本用 ``config/fwd_*.yaml`` 匹配文件，结果一个也没匹配到，所有参与参数扫描的模型族都保留了全部配置，且没有任何提示。
    """Trim training menu YAMLs to at most _MAX_CONFIGS_PER_FAMILY for sweep families.

    The menus live at ``config/training/fwd_*.yaml``. An earlier copy of this
    function globbed ``config/fwd_*.yaml``, matched nothing, and silently left
    every sweep family at full width.
    """
    training_dir = cs_config_dir / "training"
    label_root = training_dir if training_dir.exists() else cs_config_dir
    for label_yaml in label_root.glob("fwd_*.yaml"):
        data = yaml.safe_load(label_yaml.read_text())
        if data is None or not isinstance(data, dict):
            continue
        trimmed = False
        for family, configs in data.items():
            if (
                family in _TRIM_FAMILIES
                and isinstance(configs, list)
                and len(configs) > _MAX_CONFIGS_PER_FAMILY
            ):
                data[family] = _spread(configs, _MAX_CONFIGS_PER_FAMILY)
                trimmed = True
        if trimmed:
            with open(label_yaml, "w") as f:
                yaml.dump(data, f, default_flow_style=False)
