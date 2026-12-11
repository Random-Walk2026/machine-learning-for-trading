# 中文说明
# 如果一次因果分析运行应被拒绝，就必须在拟合前拒绝，不能等到拟合后。
#
# `_causal_source_identity` 将声明的 `CAUSAL_RUNNER_VERSION` 写入解析后的
# 规格，但不计算模块的哈希值。因此，修改 `case_studies/utils/causal.py` 不会改变任何
# 标识，直到手动调高这个整数。版本号一经调高，所有使用解析器的拟合
# 都会立即获得新标识。此时，如果笔记本没有声明要取代哪个
# 旧标识，就会错过缓存，完成整次 DML 拟合和每一次安慰剂重拟合，最终却因写入会留下两个当前标识
# 而被拒绝。对于这种规模的面板，要花一个小时才知道的哈希值，
# 注册表本可以在第一折开始前就给出。
#
# `check_causal_supersedes` 直接调用写入时使用的规则，没有另写一遍，因此
# 这些测试要确保两者给出相同的判定。如果另写一份判断条件，
# 就可能拒绝原本可以注册的运行，也可能启动无法注册的运行。
"""The refusal a causal run earns has to arrive before the fit, not after it.

`_causal_source_identity` puts the declared `CAUSAL_RUNNER_VERSION` into the resolved
spec - it does not hash the module, so an edit to `case_studies/utils/causal.py` moves no
identity until that integer is raised by hand. When it is raised, every resolver-based fit
gets a new identity at once. A notebook that declares no
predecessor then misses the cache, pays the full DML fit and every placebo refit, and is
refused at the write for leaving two current identities. On a panel of this size that is
an hour spent to be told a hash the registry could have named before the first fold.

`check_causal_supersedes` calls the write-time rule itself rather than restating it, so
what these tests pin is that the two answer identically. A second copy of the condition
would either refuse a run that would have registered, or start one that cannot.
"""

from __future__ import annotations

import pytest

from case_studies.utils.registry.registration import (
    check_causal_supersedes,
    register_causal_run,
)

SPEC = '{"family":"causal_dml","identity_version":3,"execution_tier":"canonical"}'
LABEL = "fwd_ret_1m"


def _register(case_dir, causal_hash: str, *, supersedes: str | None = None) -> None:
    register_causal_run(
        "test_case",
        causal_hash,
        label=LABEL,
        treatment="r12_2",
        confounders_json='["Beta"]',
        embargo=1,
        n_folds=5,
        n_obs=100,
        dml_effect=0.01,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=0.02,
        confounding_bias_pct=1.0,
        refutation_p=0.5,
        refutation_n_successful=100,
        spec_json=SPEC,
        notebook="09_causal_dml",
        started_at="2026-08-27T00:00:00Z",
        elapsed_s=1.0,
        supersedes_hash=supersedes,
        case_dir=case_dir,
    )


def _check(case_dir, causal_hash: str, *, supersedes: str | None = None) -> None:
    check_causal_supersedes(
        "test_case",
        causal_hash,
        label=LABEL,
        tier="canonical",
        supersedes_hash=supersedes,
        case_dir=case_dir,
    )


class TestWhatItStops:
    def test_a_second_identity_declaring_nothing_is_refused_up_front(self, tmp_path) -> None:
        _register(tmp_path, "aaaa11112222")
        with pytest.raises(ValueError, match="set SUPERSEDES_CAUSAL to aaaa11112222"):
            _check(tmp_path, "bbbb33334444")

    def test_the_refusal_names_the_hash_the_run_has_to_declare(self, tmp_path) -> None:
        # 提前检查的目的就在于，提示会说明该怎么做，
        # 而且收到提示时，照做的成本还很低。
        _register(tmp_path, "aaaa11112222")
        with pytest.raises(ValueError) as raised:
            _check(tmp_path, "bbbb33334444")
        assert "aaaa11112222" in str(raised.value)

    def test_a_declaration_naming_something_the_registry_does_not_hold_is_refused(
        self, tmp_path
    ) -> None:
        _register(tmp_path, "aaaa11112222")
        with pytest.raises(ValueError, match="not a current canonical identity"):
            _check(tmp_path, "bbbb33334444", supersedes="feedfacefeed")


class TestWhatItLetsThrough:
    def test_the_first_identity_for_a_label_needs_no_predecessor(self, tmp_path) -> None:
        _check(tmp_path, "aaaa11112222")

    def test_a_reader_with_no_registry_at_all_is_not_refused(self, tmp_path) -> None:
        # 刚克隆的仓库通常就是这种状态：Git 会忽略 `run_log/`，因此第一个
        # 运行此笔记本的人没有任何因果运行记录，也没有需要停用的旧标识。
        _check(tmp_path / "fresh", "aaaa11112222")

    def test_a_declared_predecessor_the_registry_holds_passes(self, tmp_path) -> None:
        _register(tmp_path, "aaaa11112222")
        _check(tmp_path, "bbbb33334444", supersedes="aaaa11112222")

    def test_re_running_the_identity_already_on_record_passes(self, tmp_path) -> None:
        # 重新运行时会解析出相同的哈希值，运行器会从缓存返回结果。但如果因其他原因
        # 未命中缓存，就会执行这项检查，因此检查必须允许重写
        # 即将更新的那条记录。
        _register(tmp_path, "aaaa11112222")
        _check(tmp_path, "aaaa11112222")


class TestItIsTheSameRule:
    @pytest.mark.parametrize(
        ("declared", "expected"),
        [(None, False), ("feedfacefeed", False), ("aaaa11112222", True)],
    )
    def test_the_check_and_the_write_agree_on_every_declaration(
        self, tmp_path, declared, expected
    ) -> None:
        # 中文说明
        # 两处共用同一套判定逻辑，就是为了防止这里出现不一致。
        #
        # 无论哪一边更严格，都会出问题：检查比写入规则严格，就会拒绝原本可以注册的运行；
        # 检查比写入规则宽松，原本想省下的那一个小时
        # 还是会花在计算上。
        """A disagreement here is the defect this shares one derivation to prevent.

        Either direction is a real failure: a check stricter than the write refuses a run
        that would have registered, and a check looser than the write is the hour of
        compute this exists to save, spent anyway.
        """
        _register(tmp_path, "aaaa11112222")

        def survives(call) -> bool:
            try:
                call()
            except ValueError:
                return False
            return True

        checked = survives(lambda: _check(tmp_path, "bbbb33334444", supersedes=declared))
        written = survives(lambda: _register(tmp_path, "bbbb33334444", supersedes=declared))
        assert checked == written == expected
