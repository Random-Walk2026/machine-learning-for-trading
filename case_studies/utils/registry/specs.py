# 中文说明
# 实验注册表的规格处理与哈希计算辅助函数。
"""Specification and hashing helpers for the experiment registry."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 默认随机种子必须与 utils.modeling.RANDOM_SEED 一致。
# 此处重复定义该值，以免将整个建模软件栈（torch 等）
# 导入轻量级注册表模块。
DEFAULT_SEED = 42

# 每份训练规格的必填字段。强制要求提供 ``seed``，确保
# 使用不同随机种子的两次运行总会产生不同的哈希值。
_REQUIRED_SPEC_FIELDS = {"family", "label", "seed"}

IDENTITY_VERSION = 3
LEGACY_IDENTITY_VERSION = 2
SUPPORTED_IDENTITY_VERSIONS = {LEGACY_IDENTITY_VERSION, IDENTITY_VERSION}
_V2_PROVENANCE_FIELDS = {
    "chapter",
    "config_name",
    "created_at",
    "display_name",
    "entry_point",
    "friendly_name",
    "git_commit",
    "notebook_path",
    "preset_path",
    "runtime",
    "runtime_provenance",
}

# ---------------------------------------------------------------------------
# 哈希计算
# ---------------------------------------------------------------------------

HASH_LENGTH = 12


def _canonical_value(value: Any, *, path: str = "$") -> Any:
    # 中文说明
    # 返回参与标识计算的对象所对应的受支持 JSON 值。
    """Return the supported JSON value for an identity-bearing object."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"canonical values must be finite at {path}")
        return 0.0 if value == 0 else value
    if isinstance(value, Enum):
        return _canonical_value(value.value, path=path)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"canonical mappings require string keys at {path}")
        return {key: _canonical_value(value[key], path=f"{path}.{key}") for key in sorted(value)}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_canonical_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    item = getattr(value, "item", None)
    if callable(item):
        converted = item()
        if converted is not value:
            return _canonical_value(converted, path=path)
    raise TypeError(f"unsupported canonical value {type(value).__name__} at {path}")


def canonical_value(value: Any) -> Any:
    # 中文说明
    # 将参与标识计算的受支持值规范化，并验证其经过 JSON 编码和解码后仍保持一致。
    """Normalize and round-trip-check a supported identity-bearing value."""
    normalized = _canonical_value(value)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    decoded = json.loads(encoded)
    if decoded != normalized:
        raise ValueError("canonical value failed JSON round-trip validation")
    return normalized


def canonical_json(d: dict) -> str:
    # 中文说明
    # 以确定性的方式序列化为 JSON，供哈希计算使用。
    #
    # 对键排序，不添加空白字符，并以一致的方式处理浮点数和 None。
    """Deterministic JSON serialization for hashing.

    Sorted keys, no whitespace, consistent float/None handling.
    """
    if not isinstance(d, dict):
        raise TypeError("canonical_json requires a dictionary")
    return json.dumps(
        canonical_value(d),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def compute_hash(content: str, length: int = HASH_LENGTH) -> str:
    # 中文说明
    # 计算 *content* 的 SHA-256 哈希值，截取前 *length* 个十六进制字符。
    """SHA-256 of *content*, truncated to *length* hex chars."""
    return hashlib.sha256(content.encode()).hexdigest()[:length]


def _validate_spec(spec: dict) -> dict:
    # 中文说明
    # 确保 spec 包含所有必填字段，缺少随机种子时填入默认值。
    """Ensure spec contains all required fields; inject default seed if missing."""
    missing = _REQUIRED_SPEC_FIELDS - spec.keys()
    if missing == {"seed"}:
        logger.warning(
            "spec missing 'seed' — injecting default %d. Pass seed explicitly for reproducibility.",
            DEFAULT_SEED,
        )
        spec = {**spec, "seed": DEFAULT_SEED}
    elif missing:
        raise ValueError(f"spec missing required fields: {missing}")
    return spec


def training_hash_from_spec(spec: dict) -> str:
    # 中文说明
    # 根据规格字典计算 training_hash。
    #
    # 检查 ``seed`` 是否存在（若缺失则填入默认值）。
    """Compute training_hash from a spec dict.

    Validates that ``seed`` is present (injects default if missing).
    """
    spec = _validate_spec(spec)
    if spec.get("identity_version") in SUPPORTED_IDENTITY_VERSIONS:
        return compute_hash(canonical_json(project_training_identity(spec)))
    return compute_hash(canonical_json(spec))


def project_training_identity(spec: dict) -> dict:
    # 中文说明
    # 按版本返回用于确定训练语义标识的字段投影。
    """Return the versioned semantic training identity projection."""
    version = spec.get("identity_version")
    if version == IDENTITY_VERSION:
        if spec.get("resolved_spec_schema") != "ml4t.resolved-spec/v1":
            raise ValueError("version-3 identity requires ml4t.resolved-spec/v1")
        computation = canonical_value(spec.get("computation"))
        if not isinstance(computation, dict):
            raise TypeError("resolved computation must be a dictionary")
        return {
            "identity_version": IDENTITY_VERSION,
            "resolved_spec_schema": "ml4t.resolved-spec/v1",
            "family": str(spec["family"]),
            "label": str(spec["label"]),
            "seed": int(spec["seed"]),
            "execution_tier": str(spec["execution_tier"]),
            "computation": computation,
        }
    if version != LEGACY_IDENTITY_VERSION:
        raise ValueError(
            f"identity projection requires identity_version in {sorted(SUPPORTED_IDENTITY_VERSIONS)}"
        )
    projected = {
        key: copy.deepcopy(value) for key, value in spec.items() if key not in _V2_PROVENANCE_FIELDS
    }
    projected["identity_version"] = LEGACY_IDENTITY_VERSION
    return projected


def prediction_hash_from_parts(
    training_hash: str,
    checkpoint_value: int | None,
    split: str,
    *,
    checkpoint_kind: str | None = None,
    identity_version: int | None = None,
) -> str:
    # 中文说明
    # 根据定义 prediction_hash 的各个组成部分计算其值。
    """Compute prediction_hash from its defining components."""
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        if not checkpoint_kind:
            raise ValueError("versioned prediction identity requires checkpoint_kind")
        return compute_hash(
            canonical_json(
                {
                    "checkpoint_kind": checkpoint_kind,
                    "checkpoint_value": checkpoint_value,
                    "identity_version": identity_version,
                    "split": split,
                    "training_hash": training_hash,
                }
            )
        )
    cp = str(checkpoint_value) if checkpoint_value is not None else "final"
    return compute_hash(f"{training_hash}|{cp}|{split}")


# ``backtest_config.metadata`` 下的这些溯源键必须排除在回测哈希计算之外，
# 因为它们记录的是运行的启动位置和方式，
# 并不决定策略标识。``preset_path`` 是绝对文件系统路径，在宿主机上为 ``/home/.../base.yaml``，
# 在 Docker 中则为 ``/app/.../base.yaml``。将其纳入计算曾导致哈希值无法跨环境复用：
# 从不同路径重新运行参数扫描时，所有哈希值都会重新计算，
# 注册表中也会悄然出现重复记录。在此处剔除该键，既能完整保留单独存储的 ``spec_json``
# 以供溯源，也能使哈希值与路径无关。
_HASH_EXCLUDED_METADATA = ("preset_path",)

# 这些 ``backtest_config`` 键是引擎的序列化器在整批记录注册后才开始写入的，
# 下方列出了各键对应的引擎默认值。
#
# ``ml4t-backtest`` 0.1.6 的 ``to_dict`` 会无条件写出这三个键，默认值取自相应的数据类
# （``config.py`` 中的 ``lock_notional_update_mode`` 在 :920 写出、
# 在 :544 声明，``share_rounding`` 在 :937 写出、在 :738 声明。``FeedSpec.vwap_col``
# 在 ``ml4t/specs/market_data.py:71`` 声明为 ``str | None = None``）。``from_dict``
# 读回这些键时采用相同的默认值（见 :1164、:1186 和 :298 的 ``optional_str``
# ）。因此，无论省略某个键还是显式使用下方列出的值，构建的引擎配置都相同。
# 按两种写法分别计算哈希，曾导致注册表为已有的运行结果再次分配标识：
# 仅 ``sp500_equity_option_analytics`` 中就有 2,491 组重复记录，
# 每组两份产物逐字节完全相同。
# 只有当键取该默认值时才将其省略，所有非默认值仍参与哈希计算，
# 因此真正不同的配置仍有各自的
# 标识。
#
# 此处仅列出要省略的键，不列举参与哈希计算的键。凡是未在此处列出的键，
# 都会参与哈希计算。因此，即使漏列一个键，也只会另行注册一个标识，问题可见且可修复，
# 不会把两种配置合并，因为下游无法察觉这种合并。
# 每次新增条目都须经过有意且可审查的修改，并须有同样的依据：
# 引擎读回该键时采用此默认值，因此缺少该键与显式设置该值代表同一次运行。
# ``strategy.rebalance.step`` 不满足这一条件，故刻意未将其列入。
# 参见 ``tests/test_rebalance_step_identity.py``，
# 缺少该键的旧版规格可能以任意再平衡步长执行过。
_DEFAULT_ELIDED_CONFIG_KEYS: tuple[tuple[tuple[str, str], Any], ...] = (
    (("account", "lock_notional_update_mode"), "position_legs"),
    (("feed", "vwap_col"), None),
    (("position_sizing", "share_rounding"), "nearest"),
)


def _is_engine_default(value: Any, default: Any) -> bool:
    # 中文说明
    # 当 *value* 为引擎默认值时返回 True，比较时不进行跨类型强制转换。
    #
    # 在 Python 中，``False == 0`` 和 ``True == 1`` 均成立，因此对布尔默认值比较对象标识，
    # 对其他默认值则要求类型和值均完全相同：如果默认值为 ``False``，
    # 而规格中给出的是 ``0``，就代表不同的值，
    # 该规格必须保留独立的标识。
    """True when *value* is the engine default, with no cross-type coercion.

    ``False == 0`` and ``True == 1`` in Python, so a boolean default compares by
    identity and every other default by exact type as well as value: a spec
    carrying ``0`` where the default is ``False`` describes a different value and
    must keep its own identity.
    """
    if default is None:
        return value is None
    if isinstance(default, bool):
        return value is default
    return type(value) is type(default) and value == default


def _hashable_strategy_spec(strategy_spec: dict) -> dict:
    # 中文说明
    # 返回 *strategy_spec* 的副本，剔除不可移植的溯源信息以供哈希计算。
    """Copy of *strategy_spec* with non-portable provenance stripped for hashing."""
    spec = copy.deepcopy(strategy_spec)
    spec.pop("_runtime_backtest_config", None)
    strategy = spec.get("strategy")
    if isinstance(strategy, dict):
        signal = strategy.get("signal")
        if isinstance(signal, dict):
            # ``long_only`` 过去是隐式默认值。移除显式写出的默认值，
            # 使未指定方向的旧版规格与当前规格保持相同的语义标识。
            # 非默认方向仍参与哈希计算。
            direction = str(signal.get("direction", "long_only")).strip().lower()
            if direction == "long_only":
                signal.pop("direction", None)
    backtest_config = spec.get("backtest_config")
    if isinstance(backtest_config, dict):
        metadata = backtest_config.get("metadata")
        if isinstance(metadata, dict):
            for key in _HASH_EXCLUDED_METADATA:
                metadata.pop(key, None)
        for (section, key), default in _DEFAULT_ELIDED_CONFIG_KEYS:
            block = backtest_config.get(section)
            if isinstance(block, dict) and key in block and _is_engine_default(block[key], default):
                block.pop(key)
    return spec


def backtest_hash_from_parts(
    prediction_hash: str,
    strategy_spec: dict,
    *,
    identity_version: int | None = None,
) -> str:
    # 中文说明
    # 根据 prediction_hash + 策略规格计算 backtest_hash。
    #
    # 计算哈希前先剔除不可移植的溯源信息（见 ``_HASH_EXCLUDED_METADATA``），
    # 使同一策略无论在何处运行都得到相同的哈希值。
    # 如果引擎写入的配置键取其默认值（见
    # ``_DEFAULT_ELIDED_CONFIG_KEYS``），也会省略该键。这样，即使序列化器开始
    # 显式写入原本隐含的默认值，整批记录的键也不会改变。
    """Compute backtest_hash from prediction_hash + strategy spec.

    Non-portable provenance (see ``_HASH_EXCLUDED_METADATA``) is stripped before
    hashing so the same strategy hashes identically regardless of where it runs,
    and config keys the engine writes at their own default (see
    ``_DEFAULT_ELIDED_CONFIG_KEYS``) are elided so a serializer that starts
    writing an implicit default down does not re-key the corpus.
    """
    hashable = _hashable_strategy_spec(strategy_spec)
    resolved_version = identity_version or strategy_spec.get("identity_version")
    return backtest_hash_from_hashable(prediction_hash, hashable, identity_version=resolved_version)


def backtest_hash_from_hashable(
    prediction_hash: str,
    hashable: dict,
    *,
    identity_version: int | None = None,
) -> str:
    # 中文说明
    # 对已精简为可哈希形式的策略规格计算哈希值。
    #
    # 此接口供读取方按*不同于当前规则*的精简规则计算地址。
    # 例如，迁移时可能需要确定某条已存储记录在开始省略某个键之前的哈希值。
    # 如果读取方自行重写最后这段哈希逻辑，两套实现就容易产生偏差。
    """Hash a strategy spec already reduced to its hashable view.

    The seam exists for readers that have to compute an address under a *different*
    reduction than today's - a migration asking what a stored row hashed to before a key
    started being elided, say. Reimplementing this tail beside them is how the two drift.
    """
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        return compute_hash(
            canonical_json(
                {
                    "identity_version": identity_version,
                    "prediction_hash": prediction_hash,
                    "strategy": hashable,
                }
            )
        )
    return compute_hash(f"{prediction_hash}|{canonical_json(hashable)}")


# ---------------------------------------------------------------------------
# 预设加载器
# ---------------------------------------------------------------------------

_CONFIG_DIR: Path | None = None


def _get_config_dir() -> Path:
    # 中文说明
    # 按需解析共享配置目录，并缓存结果。
    """Resolve shared config directory (lazy, cached)."""
    global _CONFIG_DIR
    output_root = os.environ.get("ML4T_OUTPUT_DIR")
    if output_root:
        output_config = Path(output_root) / "config"
        if output_config.is_dir():
            return output_config
    if _CONFIG_DIR is None:
        from utils.paths import REPO_ROOT

        _CONFIG_DIR = REPO_ROOT / "case_studies" / "config"
    return _CONFIG_DIR


def load_preset(family: str, config_name: str) -> dict:
    # 中文说明
    # 加载模型预设 YAML 文件。
    #
    # 在所有 ``case_studies/config/{model_type}/`` 子目录中查找
    # ``{config_name}.yaml``。
    #
    # 返回的字典包含 family、config_name、library、params，
    # 还可能包含 checkpoint_interval、max_iterations。
    #
    # 若预设不存在，则抛出 FileNotFoundError。
    """Load a model preset YAML file.

    Searches all ``case_studies/config/{model_type}/`` subdirectories for
    ``{config_name}.yaml``.

    Returns dict with keys: family, config_name, library, params,
    and optionally checkpoint_interval, max_iterations.

    Raises FileNotFoundError if the preset doesn't exist.
    """
    import yaml

    from utils.modeling import _enrich_config

    config_dir = _get_config_dir()
    matches = list(config_dir.glob(f"*/{config_name}.yaml"))
    if not matches:
        raise FileNotFoundError(f"No preset found: {config_name}.yaml in {config_dir}/*/")
    with open(matches[0]) as f:
        preset = yaml.safe_load(f)
    return _enrich_config(preset, matches[0])


def build_training_spec(
    family: str,
    config_name: str,
    label: str,
    *,
    n_folds: int,
    feature_sets: list[str] | None = None,
    n_epochs: int | None = None,
    max_bin: int | None = None,
    num_class: int | None = None,
    checkpoint_interval: int | None = None,
    seed: int = DEFAULT_SEED,
    causal_params: dict | None = None,
    extra_params: dict | None = None,
    train_sample_frac: float = 1.0,
    input_lineage: dict | None = None,
) -> dict:
    # 中文说明
    # 结合预设和案例研究的上下文构建完整的训练规格。
    #
    # 生成的规格可以确定性地计算哈希值，其格式与现有注册表数据库中
    # 存储的详细规格一致。
    #
    # 参数
    # ----------
    # family : str
    #     模型家族（gbm、linear、deep_learning、tabular_dl、latent_factors、causal_dml）。
    # config_name : str
    #     与预设文件匹配的配置名称（例如 "leaves_15_huber"）。
    # label : str
    #     目标标签（例如 "fwd_ret_21d"）。
    # n_folds : int
    #     交叉验证的折数。
    # feature_sets : list[str], 可选
    #     特征集名称。默认值为 ["financial", "model_based"]。
    # n_epochs : int, 可选
    #     覆盖 DL/TabM/Latent 的 n_epochs（为 None 时使用预设默认值）。
    # max_bin : int, 可选
    #     LightGBM 的 max_bin（GPU 使用 63，CPU 使用 255）。该值会加入 GBM 参数。
    # num_class : int, 可选
    #     多分类 GBM 的类别数。
    # checkpoint_interval : int, 可选
    #     覆盖检查点间隔（为 None 时使用预设默认值）。
    # seed : int
    #     随机种子。
    # causal_params : dict, 可选
    #     案例研究特有的因果 DML 参数（处理变量、混杂变量、隔离期）。
    # extra_params : dict, 可选
    #     要合并到 params 字典中的额外参数。
    # input_lineage : dict, 可选
    #     已认证的案例研究注册表所使用的旧版顶层模型输入标识。
    #     新的调用方应将 ``input_data_spec`` 放入
    #     ``extra_params``。
    """Build a complete training spec from a preset + case-study context.

    The resulting spec is deterministically hashable and matches the
    rich format stored in existing registry DBs.

    Parameters
    ----------
    family : str
        Model family (gbm, linear, deep_learning, tabular_dl, latent_factors, causal_dml).
    config_name : str
        Config name matching a preset file (e.g. "leaves_15_huber").
    label : str
        Target label (e.g. "fwd_ret_21d").
    n_folds : int
        Number of CV folds.
    feature_sets : list[str], optional
        Feature set names. Default: ["financial", "model_based"].
    n_epochs : int, optional
        Override for DL/TabM/Latent n_epochs (preset default used if None).
    max_bin : int, optional
        LightGBM max_bin (63 for GPU, 255 for CPU). Added to GBM params.
    num_class : int, optional
        Number of classes for multiclass GBM.
    checkpoint_interval : int, optional
        Override for checkpoint interval (preset default used if None).
    seed : int
        Random seed.
    causal_params : dict, optional
        Case-study-specific causal DML params (treatment, confounders, embargo).
    extra_params : dict, optional
        Additional params to merge into the params dict.
    input_lineage : dict, optional
        Legacy top-level model-input identity used by certified case-study
        registries. New callers should place ``input_data_spec`` in
        ``extra_params``.
    """
    preset = load_preset(family, config_name)

    if feature_sets is None:
        feature_sets = ["financial", "model_based"]

    # 以预设参数为起点
    params = dict(preset.get("params", {}))

    # 构建规格的公共字段
    spec: dict = {
        "config_name": config_name,
        "family": family,
        "feature_sets": feature_sets,
        "label": label,
        "library": preset.get("library", ""),
        "n_folds": n_folds,
        "seed": seed,
    }
    if input_lineage is not None:
        spec["input_lineage"] = copy.deepcopy(input_lineage)

    # 各模型家族特有的字段
    if family == "gbm":
        spec["max_iterations"] = preset.get("max_iterations", 500)
        spec["checkpoint_interval"] = checkpoint_interval or preset.get("checkpoint_interval", 50)
        if preset.get("huber_alpha_scale") is not None:
            params["huber_alpha_scale"] = preset["huber_alpha_scale"]
        if max_bin is not None:
            params["max_bin"] = max_bin
        if num_class is not None and num_class > 2:
            params["num_class"] = num_class

    elif family in ("deep_learning", "tabular_dl"):
        cp = checkpoint_interval or preset.get("checkpoint_interval", 5)
        spec["checkpoint_interval"] = cp
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs

    elif family == "latent_factors":
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs
        for field in (
            "checkpoint_interval",
            "checkpoint_epochs",
            "n_epochs_unc",
            "n_epochs_moment",
            "n_epochs_cond",
            "burn_in_epochs",
            "beta_n_epochs",
            "beta_checkpoint_interval",
            "beta_checkpoint_epochs",
            "beta_default_checkpoint",
        ):
            value = preset.get(field)
            if value not in (None, (), []):
                spec[field] = value

    elif family == "causal_dml":
        if causal_params:
            params.update(causal_params)

    # 合并额外参数
    if extra_params:
        params.update(extra_params)

    spec["params"] = params

    if 0.0 < train_sample_frac < 1.0:
        spec["train_sample_frac"] = float(train_sample_frac)

    return spec


# 将此函数放在这里，是因为 `insight_chapter` 会在模块作用域导入 torch，
# 以确保 CUDA 运行时按所需顺序加载。从规格中读取折数不需要这些操作，
# 而 `test-unit-data` 作业并不安装 torch。此前仅为了这个函数而导入 torch，
# 就导致该作业失败。`insight_chapter` 会重新导出该函数名，因此调用方无需修改。
def declared_fold_count(spec: dict) -> int:
    # 中文说明
    # 返回训练规格声明的折数，未声明时返回 0。
    #
    # 目前有两种规格格式在用。标识 v3 将折数嵌套存放在
    # ``computation.expected_prediction_keys`` 下。``build_training_spec`` 仍会生成 v2 格式，
    # ``run_dl_cv`` 使用这一格式，且 ``LEGACY_IDENTITY_VERSION`` 仍受支持。v2 格式将
    # ``n_folds`` 放在顶层，完全没有 ``computation`` 键。
    #
    # 仅读取顶层字段会使每条 v3 记录都返回 0，而七个在用注册表中，除四次训练运行外，
    # 其余均为 v3。此前，采用这种读法的各个调用方都只在对应案例研究没有记录可选时才会被执行。
    # 扩大 CI 测试夹具的取样范围、改为按标签取样后，
    # `13_dl_time_series/12_case_study_insights` 和 `14_latent_factors/09_case_study_insights`
    # 首次各自取得了一条 `sp500_equity_option_analytics` 记录。尽管规格声明了两折，两者都抛出了
    # “未声明 n_folds”的错误。
    """The number of folds a training spec declares, 0 where it declares none.

    Two spec shapes are live. Identity v3 nests the count under
    ``computation.expected_prediction_keys``; the v2 shape that ``build_training_spec`` still
    emits - ``run_dl_cv`` uses it, and ``LEGACY_IDENTITY_VERSION`` is still supported - carries
    ``n_folds`` at the top level and has no ``computation`` key at all.

    Reading only the top level answers 0 for every v3 row, which is all but four training runs
    across the seven live registries. Every caller that did so was reachable only while its
    case study had no rows to select from: widening the CI fixture to sample per label gave
    `13_dl_time_series/12_case_study_insights` and `14_latent_factors/09_case_study_insights`
    a `sp500_equity_option_analytics` row for the first time, and both raised "n_folds is not
    declared" against specs that declare two.
    """
    computation = spec.get("computation") or {}
    return int(
        (computation.get("expected_prediction_keys") or {}).get("n_folds")
        or spec.get("n_folds")
        or 0
    )
