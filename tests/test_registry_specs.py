# 中文说明
# case_studies/utils/registry/specs.py 的测试。
#
# 哈希计算的确定性至关重要。注册表按内容寻址，
# 因此哈希计算中的任何细微变化（键的顺序、分隔符的选择、随机种子的处理方式）
# 都会在不报错的情况下生成重复的运行记录，并破坏沿袭关系。
#
# 这些测试逐字节固定哈希输出，确保即使重新排版
# canonical_json 或 compute_hash，已有运行的地址也不会改变。
"""Tests for case_studies/utils/registry/specs.py.

Hashing determinism is load-bearing: the registry is a content-addressed
store, so any perturbation to hash computation (key ordering, separator
choice, seed handling) silently duplicates runs and corrupts lineage.

These tests pin the exact byte-for-byte hash output so a reformat of
canonical_json or compute_hash cannot change the addresses of existing runs.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from case_studies.utils.registry import registration
from case_studies.utils.registry.specs import (
    _DEFAULT_ELIDED_CONFIG_KEYS,
    DEFAULT_SEED,
    HASH_LENGTH,
    _is_engine_default,
    _validate_spec,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    compute_hash,
    prediction_hash_from_parts,
    training_hash_from_spec,
)

# -----------------------------------------------------------------------------
# canonical_json — 确定性序列化
# -----------------------------------------------------------------------------


def test_canonical_json_sorts_keys() -> None:
    a = canonical_json({"b": 2, "a": 1})
    b = canonical_json({"a": 1, "b": 2})
    assert a == b
    assert a == '{"a":1,"b":2}'


def test_canonical_json_uses_compact_separators() -> None:
    assert canonical_json({"x": 1}) == '{"x":1}'


def test_canonical_json_stringifies_unserializable_via_default() -> None:
    # 中文说明
    # Path、Enum 或类似 datetime 的字段由 `default=str` 兜底处理，
    # 因此规约不会因这些字段而序列化失败。
    """Path/Enum/datetime-like fields fall through `default=str` so a spec
    never fails serialization."""
    from pathlib import Path

    out = canonical_json({"path": Path("/tmp/x.parquet")})
    assert "/tmp/x.parquet" in out


def test_canonical_json_is_deterministic_across_nested_structures() -> None:
    spec = {
        "outer": {"b": [3, 2, 1], "a": {"z": 9, "y": 8}},
        "flat": 42,
    }
    first = canonical_json(spec)
    second = canonical_json(spec)
    assert first == second
    # 每一层的键都按序排列
    assert first.index('"a":') < first.index('"b":')
    assert first.index('"y":') < first.index('"z":')


# -----------------------------------------------------------------------------
# compute_hash — sha256 截断不变量
# -----------------------------------------------------------------------------


def test_compute_hash_default_length_is_12() -> None:
    h = compute_hash("anything")
    assert len(h) == HASH_LENGTH == 12


def test_compute_hash_is_prefix_of_full_sha256() -> None:
    content = "some_training_content"
    expected_prefix = hashlib.sha256(content.encode()).hexdigest()[:12]
    assert compute_hash(content) == expected_prefix


def test_compute_hash_length_override_respects_arg() -> None:
    assert len(compute_hash("x", length=6)) == 6
    assert len(compute_hash("x", length=64)) == 64


# -----------------------------------------------------------------------------
# training_hash_from_spec
# -----------------------------------------------------------------------------


def _base_spec(**overrides) -> dict:
    spec = {
        "family": "linear",
        "label": "fwd_ret_21d",
        "seed": 42,
        "n_folds": 5,
    }
    spec.update(overrides)
    return spec


def test_training_hash_is_deterministic() -> None:
    spec = _base_spec()
    assert training_hash_from_spec(spec) == training_hash_from_spec(dict(spec))


def test_training_hash_differs_when_seed_changes() -> None:
    assert training_hash_from_spec(_base_spec(seed=1)) != training_hash_from_spec(
        _base_spec(seed=2)
    )


def test_training_hash_differs_when_family_changes() -> None:
    assert training_hash_from_spec(_base_spec(family="gbm")) != training_hash_from_spec(
        _base_spec(family="linear")
    )


def test_training_hash_differs_when_label_changes() -> None:
    assert training_hash_from_spec(_base_spec(label="fwd_ret_5d")) != training_hash_from_spec(
        _base_spec(label="fwd_ret_21d")
    )


def test_training_hash_invariant_under_key_order() -> None:
    # 中文说明
    # 调用方代码可以按任意顺序构建规约字典，哈希值都必须相同。
    """Client code may build the spec dict in arbitrary order; hash must be stable."""
    spec_a = {"family": "gbm", "label": "fwd_ret_21d", "seed": 42}
    spec_b = {"seed": 42, "label": "fwd_ret_21d", "family": "gbm"}
    assert training_hash_from_spec(spec_a) == training_hash_from_spec(spec_b)


# -----------------------------------------------------------------------------
# 规约验证
# -----------------------------------------------------------------------------


def test_validate_spec_missing_seed_injects_default(caplog) -> None:
    # 中文说明
    # 如果仅缺少随机种子，就发出警告并填入 DEFAULT_SEED。
    """Missing-seed-only case: warn and inject DEFAULT_SEED."""
    with caplog.at_level("WARNING"):
        enriched = _validate_spec({"family": "gbm", "label": "fwd_ret_5d"})

    assert enriched["seed"] == DEFAULT_SEED
    assert "missing 'seed'" in caplog.text


def test_validate_spec_missing_multiple_fields_raises() -> None:
    # 中文说明
    # 除仅缺少随机种子外，缺少任何其他必填字段都会报错并终止。
    """Anything beyond a missing seed is a hard error."""
    with pytest.raises(ValueError, match="missing required fields"):
        _validate_spec({"family": "gbm"})  # 缺少 label + seed


def test_validate_spec_does_not_mutate_original() -> None:
    original = {"family": "gbm", "label": "x"}
    enriched = _validate_spec(original)
    assert "seed" not in original  # 原字典未被修改
    assert enriched["seed"] == DEFAULT_SEED


# -----------------------------------------------------------------------------
# prediction_hash_from_parts
# -----------------------------------------------------------------------------


def test_prediction_hash_combines_training_hash_checkpoint_split() -> None:
    h = prediction_hash_from_parts("abc123", 100, "val")
    # 精确重建用于计算哈希的内容，将所得哈希值与公共 API 的返回值比较
    assert h == compute_hash("abc123|100|val")


def test_prediction_hash_none_checkpoint_becomes_final() -> None:
    h_none = prediction_hash_from_parts("abc", None, "val")
    h_final_str = prediction_hash_from_parts("abc", None, "val")  # 相同的调用
    assert h_none == compute_hash("abc|final|val")
    assert h_none == h_final_str


def test_prediction_hash_distinct_on_split() -> None:
    assert prediction_hash_from_parts("abc", 1, "val") != prediction_hash_from_parts(
        "abc", 1, "test"
    )


def test_prediction_hash_distinct_on_checkpoint() -> None:
    assert prediction_hash_from_parts("abc", 10, "val") != prediction_hash_from_parts(
        "abc", 20, "val"
    )


# -----------------------------------------------------------------------------
# backtest_hash_from_parts
# -----------------------------------------------------------------------------


def test_backtest_hash_combines_prediction_hash_and_strategy_spec() -> None:
    strategy = {"signal": {"method": "equal_weight_top_k", "top_k": 10}}
    h = backtest_hash_from_parts("pred123", strategy)
    assert h == compute_hash(f"pred123|{canonical_json(strategy)}")


def test_backtest_hash_sensitive_to_strategy_change() -> None:
    base = {"top_k": 10}
    variant = {"top_k": 20}
    assert backtest_hash_from_parts("p1", base) != backtest_hash_from_parts("p1", variant)


def test_backtest_hash_invariant_under_strategy_key_order() -> None:
    a = {"signal": {"method": "x", "top_k": 10}, "allocation": {"method": "eq"}}
    b = {"allocation": {"method": "eq"}, "signal": {"top_k": 10, "method": "x"}}
    assert backtest_hash_from_parts("p", a) == backtest_hash_from_parts("p", b)


def test_backtest_hash_excludes_runtime_config_object() -> None:
    planned = {
        "version": 2,
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 10}},
        "backtest_config": {"cash": {"initial": 100_000.0}},
    }
    runtime = {**planned, "_runtime_backtest_config": object()}

    assert backtest_hash_from_parts("pred", runtime) == backtest_hash_from_parts("pred", planned)


def test_backtest_hash_normalizes_default_long_only_direction() -> None:
    implicit = {"strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 5}}}
    explicit = {
        "strategy": {
            "signal": {
                "method": "equal_weight_top_k",
                "top_k": 5,
                "direction": "long_only",
            }
        }
    }
    short = {
        "strategy": {
            "signal": {
                "method": "equal_weight_top_k",
                "top_k": 5,
                "direction": "short_only",
            }
        }
    }
    assert backtest_hash_from_parts("p", implicit) == backtest_hash_from_parts("p", explicit)
    assert backtest_hash_from_parts("p", implicit) != backtest_hash_from_parts("p", short)


# -----------------------------------------------------------------------------
# 将配置键写为引擎默认值等同于省略该键
# -----------------------------------------------------------------------------

_CORPUS_SPEC = Path(__file__).parent / "data" / "backtest_spec_post_0_1_6.json"

# 该规约的来源记录，以及引擎序列化器开始写入这三个键之前
# 同一配置使用的哈希值。变更前后的记录都已登记在
# sp500_equity_option_analytics 中，两边的六个产物各自对应的 sha256 均一致。
# 唯一的其他差异是 `metadata.preset_path`，
# _HASH_EXCLUDED_METADATA 会将其剔除。
_CORPUS_PREDICTION_HASH = "8fff36062ce7"
_CORPUS_HASH_BEFORE_SERIALIZER_CHANGE = "c8212eda3bca"
_CORPUS_HASH_AS_REGISTERED_AFTER = "a25e075fd6c1"


def _corpus_spec() -> dict:
    return json.loads(_CORPUS_SPEC.read_text())


def _without_elided_keys(spec: dict) -> dict:
    # 中文说明
    # 与 0.1.6 之前的序列化器写出的规约相同，其中没有这些键。
    """The same spec as the pre-0.1.6 serializer wrote it: keys simply absent."""
    stripped = copy.deepcopy(spec)
    for (section, key), _default in _DEFAULT_ELIDED_CONFIG_KEYS:
        stripped["backtest_config"][section].pop(key, None)
    return stripped


class TestAConfigKeyAtItsEngineDefaultDoesNotReKeyTheCorpus:
    # 中文说明
    # ml4t-backtest 0.1.6 开始写入三个默认值，导致整批记录的标识发生变化。
    #
    # `to_dict` 总会按数据类的默认值写出 `account.lock_notional_update_mode`、`feed.vwap_col` 和
    # `position_sizing.share_rounding`，而
    # `from_dict` 在读回时也使用相同的默认值，因此省略键和显式写入默认值这两种
    # 规约会生成相同的引擎配置。这三个键都参与哈希计算，因此下次遍历已登记的案例时，
    # 注册表中已有的回测又被写入了第二个 `backtest_hash`。
    # `sp500_equity_option_analytics` 中由此产生了 2,491 组重复记录，
    # 每组两边的六个产物各自对应的 sha256 均一致。
    #
    # 测试夹具采用一份真实的已登记规约，因此下面的第一个测试就是回归测试。
    # 任何导致已登记地址发生变化的改动都会使测试失败。
    """ml4t-backtest 0.1.6 began writing three defaults down, and that re-keyed the corpus.

    `to_dict` emits `account.lock_notional_update_mode`, `feed.vwap_col` and
    `position_sizing.share_rounding` unconditionally from their dataclass defaults, and
    `from_dict` reads them back with those same defaults, so a spec omitting the key and a
    spec carrying the default build the same engine config. All three are hashed, so the
    next sweep of an already-registered case study wrote a second `backtest_hash` for work
    the registry already held - 2,491 twin groups in `sp500_equity_option_analytics`, with
    identical sha256 on all six artifacts on both sides.

    The fixture is a real registered spec, so the first test below is the regression: it
    fails on any change that moves a registered address.
    """

    def test_a_post_change_spec_hashes_to_the_address_it_already_has(self) -> None:
        assert (
            backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, _corpus_spec())
            == _CORPUS_HASH_BEFORE_SERIALIZER_CHANGE
        )

    def test_the_two_spellings_are_one_identity(self) -> None:
        spec = _corpus_spec()
        assert backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, spec) == backtest_hash_from_parts(
            _CORPUS_PREDICTION_HASH, _without_elided_keys(spec)
        )

    @pytest.mark.parametrize(
        ("section", "key", "value"),
        [
            ("account", "lock_notional_update_mode", "portfolio"),
            ("feed", "vwap_col", "vwap"),
            ("position_sizing", "share_rounding", "floor"),
        ],
    )
    def test_a_non_default_value_keeps_its_own_identity(
        self, section: str, key: str, value: str
    ) -> None:
        # 中文说明
        # 少了对非默认值的这部分检查，就无法区分仅省略默认值与直接删除整个键这两种行为。
        """Without this half the elision is indistinguishable from dropping the key."""
        changed = _corpus_spec()
        changed["backtest_config"][section][key] = value

        assert (section, key) in {path for path, _ in _DEFAULT_ELIDED_CONFIG_KEYS}
        assert (
            backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, changed)
            != _CORPUS_HASH_BEFORE_SERIALIZER_CHANGE
        )
        assert backtest_hash_from_parts(
            _CORPUS_PREDICTION_HASH, changed
        ) != backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, _without_elided_keys(changed))

    def test_an_unlisted_key_is_hashed_even_at_its_default(self) -> None:
        # 中文说明
        # 这条规则逐项列出可省略的键，并非“删除所有取默认值的键”。
        #
        # 2026-09-18 对九个标准注册表中全部 27,152 个已登记回测的实测表明，
        # 如果省略所有取引擎默认值的键，能复现原哈希值的回测数为**零**，
        # 因为存储的规约是完整的序列化结果，且大多数键都取默认值。
        # 推广这条规范化规则会改变所有回测记录的标识。
        """The rule is an enumeration, not "drop every key that holds a default".

        Measured 2026-09-18 over all 27,152 registered backtests in the nine canonical
        registries: eliding every key equal to an engine default reproduces **zero** of
        them, because the stored specs are full serializations and most keys hold defaults.
        A generalization of this normalization re-keys the whole corpus.
        """
        spec = _corpus_spec()
        assert spec["backtest_config"]["account"]["allow_leverage"] is False
        without = copy.deepcopy(spec)
        without["backtest_config"]["account"].pop("allow_leverage")

        assert backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, spec) != backtest_hash_from_parts(
            _CORPUS_PREDICTION_HASH, without
        )

    def test_the_registered_post_change_address_is_not_recomputable(self) -> None:
        # 中文说明
        # 按新写法登记的记录已无法重新算出原先登记的哈希值，这是有意为之。
        #
        # 恢复变更前的标识可以防止下次遍历时注册表的记录数再次翻倍，
        # 代价是七个注册表中共有 11,036 条记录的哈希值
        # 无法再通过计算复现。其中 4,410 条在恢复后的标识下有对应的重复记录，
        # 其余记录需要在注册表一侧重新映射。
        """The rows written under the new spelling no longer recompute - by design.

        Restoring the pre-change identity is what stops the next sweep from doubling a
        registry again, and the price is that 11,036 rows across seven registries carry a
        hash nothing recomputes. 4,410 of them have a twin under the restored identity;
        the rest need a registry-side remap.
        """
        assert (
            backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, _corpus_spec())
            != _CORPUS_HASH_AS_REGISTERED_AFTER
        )


class TestTheElidedDefaultsAreTheEnginesOwn:
    def test_each_recorded_default_is_what_the_engine_writes(self) -> None:
        # 中文说明
        # 只要引擎中的默认值发生变化，这里的测试就必须失败，以免两种配置被悄然合并。
        #
        # 这些值保存在本仓库中，无需在计算哈希时从引擎读取，
        # 因此已登记运行的地址只取决于规约和此处的源码。如果
        # ml4t-backtest 更改其中一个默认值，旧规约省略相应的键就不再代表
        # 这里记录的值，此时必须重新审视相应条目，不能直接沿用。
        """A default that moves in the engine must fail here, not merge two configs silently.

        The values live in this repo rather than being read from the engine at hash time so
        the address of a registered run depends only on the spec and this source. If
        ml4t-backtest changes one of these defaults, an old spec's absent key no longer means
        this value, and the entry has to be reconsidered rather than followed.
        """
        from ml4t.backtest.config import BacktestConfig

        written = BacktestConfig().to_dict()
        for (section, key), default in _DEFAULT_ELIDED_CONFIG_KEYS:
            assert written[section][key] == default, f"{section}.{key} moved in ml4t-backtest"

    @pytest.mark.parametrize(
        ("value", "default", "expected"),
        [
            (None, None, True),
            ("x", None, False),
            (False, False, True),
            (0, False, False),
            (1, True, False),
            ("nearest", "nearest", True),
            ("floor", "nearest", False),
            (1, 1.0, False),
        ],
    )
    def test_default_comparison_does_not_coerce(self, value, default, expected: bool) -> None:
        # 中文说明
        # 在 Python 中，`False == 0` 成立，因此不能将规约中的 0 解读为默认值 False。
        """`False == 0` in Python, so a spec carrying 0 must not read as the default False."""
        assert _is_engine_default(value, default) is expected


# -----------------------------------------------------------------------------
# 回归测试基准 — 标准规约的确切哈希值
# -----------------------------------------------------------------------------


def test_training_hash_regression_pin_for_canonical_spec() -> None:
    # 中文说明
    # 固定最小有效规约的确切哈希值。更改此值
    # 会使注册表中的所有现有条目失效，因此任何变更都应通过
    # 明确的迁移完成，不能因重构而意外发生。
    """Pin the exact hash of a minimal valid spec. Changing this value
    invalidates every existing registry entry — so any change should be an
    explicit migration, not an accidental refactor."""
    spec = {"family": "linear", "label": "fwd_ret_21d", "seed": 42}
    content = json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)
    expected = hashlib.sha256(content.encode()).hexdigest()[:12]

    assert training_hash_from_spec(spec) == expected


def test_legacy_input_lineage_remains_part_of_certified_registry_identity() -> None:
    lineage = {"fingerprint": "certified", "artifacts": {"features": {"sha256": "abc"}}}
    spec = build_training_spec(
        "linear",
        "ols",
        "fwd_ret_5d",
        n_folds=2,
        input_lineage=lineage,
    )

    assert spec["input_lineage"] == lineage
    assert training_hash_from_spec(spec) != training_hash_from_spec(
        build_training_spec("linear", "ols", "fwd_ret_5d", n_folds=2)
    )


def test_pca_preset_preserves_shipped_registry_identity() -> None:
    spec = build_training_spec(
        "latent_factors",
        "pca",
        "fwd_ret_5d",
        n_folds=5,
        n_epochs=50,
    )

    assert spec["library"] == "sklearn"
    assert spec["params"] == {"n_factors": 5}
    assert training_hash_from_spec(spec) == "c59b8988c8c7"


def test_epoch_registration_merges_spec_extra_params_on_preset_path(monkeypatch) -> None:
    captured = {}

    def capture_training_run(case_study, *, spec, **kwargs):
        captured["case_study"] = case_study
        captured["spec"] = spec
        return training_hash_from_spec(spec)

    monkeypatch.setattr(registration, "register_training_run", capture_training_run)
    monkeypatch.setattr(registration, "register_prediction_set", lambda *args, **kwargs: "pred")

    result = registration.register_epoch_checkpoint(
        "etfs",
        family="tabular_dl",
        library="tabm",
        config_name="tabm_s",
        label="fwd_ret_21d",
        n_folds=8,
        n_epochs=100,
        best_epoch=50,
        ic_mean=0.01,
        predictions=None,
        spec_extra_params={
            "batch_size": 4096,
            "input_data_spec": {"input_digest": "sha256:input"},
        },
    )

    assert captured["case_study"] == "etfs"
    assert captured["spec"]["params"]["batch_size"] == 4096
    assert captured["spec"]["params"]["input_data_spec"]["input_digest"] == "sha256:input"
    assert result == training_hash_from_spec(captured["spec"])
