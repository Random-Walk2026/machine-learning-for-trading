# 中文说明
# 用于计算 ``refutation_p`` 的安慰剂抽样结果必须保存在注册表中。
#
# 原先只保存了 p 值和成功抽样次数这两个标量，因此每个因果分析笔记本都要从内存中的结果
# 读取 ``placebo_effects``，才能绘制置换分布图。该键只在执行拟合的那次运行中有值，
# 此后每次读回结果时都没有这个键。因此，绘图代码经过条件检查后只呈现一张空图，
# 正文却仍在描述本应由该图展示的分布。
#
# 这些抽样结果是反驳检验作出判定的依据，并非诊断的副产物：仅凭 p 值看不出这些抽样
# 究竟是否有可能拒绝原假设，而抽样分布能让读者将观测效应与噪声产生的效应进行对照。
"""The placebo draws behind ``refutation_p`` must survive into the registry.

Only the scalars were stored - the p-value and the successful draw count - so every
causal notebook's permutation-distribution figure read ``placebo_effects`` off an
in-memory result. That key is populated on the run that fits and absent on every read
afterwards, so the figure rendered empty behind its guard while the prose described the
distribution it was meant to show.

The draws are the evidence for the refutation verdict rather than a diagnostic
byproduct: a p-value cannot say whether the draws could have rejected at all, and the
distribution is what shows a reader the observed effect against what noise produces.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from case_studies.research.causal import CausalResult
from case_studies.utils.causal import _placebo_draws_json
from case_studies.utils.registry.registration import register_causal_run

SPEC = '{"family":"causal_dml","identity_version":3}'
DRAWS = [0.011, -0.004, 0.002, -0.017, 0.009]

# 这两列分别保存抽样结果，每一列都必须满足相同的三项性质。
# 之所以分成两列，是因为两种统计量不同，尺度也不同：
# 读者将 `placebo_effects` 与估计值对照解读，
# 而 `refutation_p` 以 `placebo_t_stats` 为依据计算。
# 一条记录可能有前者却没有后者，修正前写入的每条记录正是如此，
# 因此必须单独验证 t 统计量列能否写入并读回、读取建列前的记录时能否处理 NULL，
# 以及是否只填充一次，不能因为效应列满足这些性质
# 就认定 t 统计量列也满足。
# （注册表列名，`_register` 的关键字参数，`CausalResult.metrics` 的键）
DRAW_COLUMNS = [
    ("refutation_placebo_json", "placebo_json", "placebo_effects"),
    ("refutation_placebo_t_json", "placebo_t_json", "placebo_t_stats"),
]


def _register(case_dir, *, placebo_json=None, placebo_t_json=None, started_at="first") -> None:
    register_causal_run(
        "test_case",
        "causal_placebo",
        label="fwd_ret_5d",
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_effect=-0.02,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=0.4,
        refutation_n_successful=len(DRAWS),
        refutation_placebo_json=placebo_json,
        refutation_placebo_t_json=placebo_t_json,
        spec_json=SPEC,
        notebook="12_causal_dml",
        started_at=started_at,
        elapsed_s=1.0,
        case_dir=case_dir,
    )


def _study(case_dir):
    # 如果只从案例目录打开一项研究，`release_case_root` 就等于 `root`，这里的测试夹具正是这种情况。
    # `CausalResult.open` 读取这一属性，以便叠加发布版本的 `run_log`。如果测试桩缺少这一属性，
    # 就会在这里失败，根本执行不到要测试的行为。
    return SimpleNamespace(root=case_dir, release_case_root=case_dir, output_root=None)


def _stored(case_dir, column="refutation_placebo_json"):
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        return db.execute(
            f"SELECT {column} FROM causal_runs WHERE causal_hash = ?",  # noqa: S608 - test-local
            ("causal_placebo",),
        ).fetchone()[0]


def test_the_draws_round_trip_from_the_fit_to_the_reader(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, placebo_json=_placebo_draws_json({"placebo_effects": DRAWS}))

    result = CausalResult.open(_study(case_dir), "causal_placebo")

    assert result.metrics["placebo_effects"] == DRAWS


def test_a_run_registered_before_the_column_existed_reads_as_empty(tmp_path) -> None:
    # 中文说明
    # 返回空列表而非 None，这样调用方只需做一次检查，无须做两次。
    """An empty list, not None, so a caller needs one check rather than two."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, placebo_json=None)

    result = CausalResult.open(_study(case_dir), "causal_placebo")

    assert result.metrics["placebo_effects"] == []


def test_re_registration_without_draws_does_not_erase_them(tmp_path) -> None:
    # 中文说明
    # 该列只填充一次。重新注册时，如果重新计算了抽样结果，就填入该列；
    # 如果没有重新计算，例如只是修正元数据或声明取代先前的记录，
    # 就不得清空先前运行留下的证据。
    """Fill-once. A re-registration that recomputes the draws fills the column; one
    that does not - a metadata correction, a supersedes declaration - must not blank
    evidence the earlier run established."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, placebo_json=_placebo_draws_json({"placebo_effects": DRAWS}))

    _register(case_dir, placebo_json=None, started_at="second")

    assert _stored(case_dir) is not None
    assert CausalResult.open(_study(case_dir), "causal_placebo").metrics["placebo_effects"] == DRAWS


def test_a_fit_that_produced_no_draws_stores_nothing(tmp_path) -> None:
    # 中文说明
    # `_placebo_draws_json` 仅根据结果是否为空来区分“没有抽样结果”和“抽样结果全为零”。
    # 这个规则是恰当的：反驳检验若没有一次成功的安慰剂抽样，就没有可展示的分布，
    # 而存入 `[]` 却会让人以为确实得到了分布。
    """`_placebo_draws_json` distinguishes 'no draws' from 'draws that were all zero'
    only by emptiness, which is the right rule: a refutation that ran no successful
    placebo has no distribution to show, and storing `[]` would claim it did."""
    assert _placebo_draws_json({"placebo_effects": []}) is None
    assert _placebo_draws_json({}) is None
    assert _placebo_draws_json({"placebo_effects": [0.0, 0.0]}) == "[0.0, 0.0]"


def test_a_tiny_frozen_share_does_not_read_as_zero():
    # 中文说明
    # 警告必须写明冻结比例，而 `.1%` 会把较小的比例四舍五入为 "0.0%"。
    #
    # 一条文字上表示一切正常的警告比没有警告更糟，因为它会让读者养成跳过下一条警告的习惯。
    # 在 nasdaq100_microstructure 的 1.2M 行因果分析预览中就测到了这种情况：
    # 冻结比例很小，按旧格式会显示为零。
    """The warning has to say how much is frozen, and `.1%` rounded small shares to "0.0%".

    A warning whose text says nothing is wrong is worse than no warning: it trains the
    reader to skip the next one. Measured on nasdaq100_microstructure's 1.2M-row causal
    preview, which froze a share small enough to print as zero under the old format.
    """
    import warnings as _warnings

    from case_studies.utils.causal import _assert_placebo_permutation_possible

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        _assert_placebo_permutation_possible(0, 100, 15, 2e-05)
    assert caught, "a nonzero frozen share must warn"
    message = str(caught[0].message)
    assert "0.0% of" not in message, message
    assert "2.00e-05" in message, message


@pytest.mark.parametrize(("column", "keyword", "metric"), DRAW_COLUMNS)
class TestBothDrawColumnsSurviveTheRegistry:
    # 中文说明
    # 现在也对 t 统计量列断言 `placebo_effects` 已具备的三项性质。
    #
    # `refutation_placebo_t_json` 是随反驳检验本身一起添加的，但这三项性质当时一项也没有得到验证：
    # 新增的测试文件只检验了内存中的反驳检验结果字典，到注册表边界就停了下来，
    # 而设置这一列正是为了让结果能够跨过这道边界。
    """The three properties `placebo_effects` had, now asserted for the t-statistic column too.

    `refutation_placebo_t_json` was added with the refutation itself and had none of them:
    the new test file exercised the in-memory refutation dict and stopped at the registry
    boundary, which is the boundary the whole column exists to cross.
    """

    @staticmethod
    def _payload(keyword):
        return {keyword: _placebo_draws_json({"placebo_effects": DRAWS})}

    def test_the_draws_round_trip_from_the_fit_to_the_reader(
        self, tmp_path, column, keyword, metric
    ):
        case_dir = tmp_path / "test_case"
        _register(case_dir, **self._payload(keyword))

        result = CausalResult.open(_study(case_dir), "causal_placebo")

        assert result.metrics[metric] == DRAWS

    def test_a_run_registered_before_the_column_existed_reads_as_empty(
        self, tmp_path, column, keyword, metric
    ):
        case_dir = tmp_path / "test_case"
        _register(case_dir)

        result = CausalResult.open(_study(case_dir), "causal_placebo")

        assert result.metrics[metric] == []

    def test_re_registration_without_draws_does_not_erase_them(
        self, tmp_path, column, keyword, metric
    ):
        case_dir = tmp_path / "test_case"
        _register(case_dir, **self._payload(keyword))

        _register(case_dir, started_at="second")

        assert _stored(case_dir, column) is not None
        assert CausalResult.open(_study(case_dir), "causal_placebo").metrics[metric] == DRAWS


def test_a_row_can_carry_effects_without_t_stats(tmp_path) -> None:
    # 中文说明
    # 在开始存储 t 统计量之前写入的每条记录都是这种形式，读者必须能够将其与完全没有抽样结果的记录
    # 区分开来：记录中有效应值，没有 t 统计量，
    # 该行的 `refutation_p` 是按旧方法计算的。
    """Every row written before t-statistics were stored has this shape, and a reader has
    to be able to tell it apart from a row with no draws at all: the effects are there, the
    t-statistics are not, and `refutation_p` on that row was computed the old way."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, placebo_json=_placebo_draws_json({"placebo_effects": DRAWS}))

    metrics = CausalResult.open(_study(case_dir), "causal_placebo").metrics

    assert metrics["placebo_effects"] == DRAWS
    assert metrics["placebo_t_stats"] == []
