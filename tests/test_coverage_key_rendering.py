# 中文说明
# 覆盖范围摘要应记录计算该摘要时使用的键表示方式。
#
# `_canonical_key_column` 决定每个键列在计算摘要前转换成什么形式。该规则曾变过一次：在加入时间列规范化之前，代码直接将其转换为 String。因此同一时点的 `Date` 表示为 `2016-01-29`，而 `Datetime("ms")` 表示为 `2016-01-29 00:00:00.000`。`value_digest` 根据转换后的数据框计算，同一组键便会得到两个不同摘要，而记录里并没有说明差异缘由。
#
# 这种差异会影响下游。`sp500_options/11_model_analysis` 按 `expected_key_digest` 给预测分组，判断哪些检查点是在完全相同的数据行上评分，可以相互比较。最初发现问题时，将各登记库按已有摘要分组的结果，与统一键表示后的分组结果比较，发现 sp500_options 中有一组被拆分，另有 us_firm_characteristics 中一组、cme_futures 中两组也被拆分。整个过程却未报错，因为组内检查只会拒绝在 `n_expected`、`n_actual` 或 `n_folds` 上不一致的成员，而被拆开的两部分在三项上全部相同。
#
# 预期中的重新运行完成后，于 2026-09-07 再次测量：4,469 条覆盖记录中有 4,303 条可以用现行规则重现，另外 166 条可以用旧规则重现。这 166 条全部来自 `us_equities_panel`，与此前预期残留的部分完全一致。**现在每个登记库内部都只使用一种键表示方式**，先前的错误拆分已消失，此检查不会拒绝目前实际存在的这批登记库。修复针对的是错误机制：下一次表示规则改变时，程序会报错，并指出原因。
"""A coverage digest records the rendering that produced it.

`_canonical_key_column` decides how each key column is rendered before it is digested, and it
has changed once: rows written before it normalized temporal columns cast them straight to
String, so a `Date` rendered `2016-01-29` and a `Datetime("ms")` of the same instant rendered
`2016-01-29 00:00:00.000`. `value_digest` is taken over the rendered frame, so the same key set
digests two ways - and the two are simply unequal, with nothing saying why.

That reaches a consumer. `sp500_options/11_model_analysis` groups predictions by
`expected_key_digest` to decide which checkpoints were scored on identical rows and are
therefore comparable. When the gap was found, grouping each registry by the stored digest against
one uniform rendering split one set in sp500_options, one in us_firm_characteristics and two in
cme_futures, and nothing raised: the guard on each group only rejects members that disagree on
`n_expected`, `n_actual` or `n_folds`, and the split halves agree on all three.

Measured again 2026-09-07, after the anticipated re-run sweep: 4,303 of 4,469 coverage
rows now reproduce under the current rendering and 166 under the legacy one - and the 166 are
all `us_equities_panel`'s, exactly the predicted residue. **No registry carries a mix any
more**, so the splits are gone and nothing here refuses a fleet that exists today. What is
fixed is the mechanism: the next rendering change arrives as an error naming its cause.

"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.registry.completeness import (
    KEY_DIGEST_RENDERING,
    LEGACY_KEY_DIGEST_RENDERING,
    coverage_key_digest,
    evaluate_prediction_coverage,
    key_digest_rendering,
    key_digest_value,
    require_comparable_key_digests,
)
from case_studies.utils.registry.registration import (
    register_prediction_set,
    register_training_run,
)

CASE_STUDY = "etfs"
LABEL = "fwd_ret_21d"


def _keys(dtype) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAA", "BBB", "AAA", "BBB"],
            "timestamp": [date(2020, 1, 2), date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 3)],
            "fold": [0, 0, 0, 0],
        }
    ).with_columns(pl.col("timestamp").cast(dtype))


def _predictions(dtype) -> pl.DataFrame:
    return _keys(dtype).with_columns(
        pl.Series("prediction", [0.1, -0.2, 0.3, -0.4]),
        pl.Series("actual", [0.01, -0.02, 0.03, -0.04]),
    )


def test_a_digest_names_the_rendering_that_produced_it() -> None:
    coverage = evaluate_prediction_coverage(_keys(pl.Date), _predictions(pl.Date))
    assert coverage.expected_key_digest.startswith(f"{KEY_DIGEST_RENDERING}:")
    assert key_digest_rendering(coverage.expected_key_digest) == KEY_DIGEST_RENDERING


def test_an_unprefixed_digest_names_no_rendering_on_its_own() -> None:
    # 中文说明
    # 没有前缀的摘要只说明它写于引入版本标记之前，而每条已存记录的摘要都没有前缀。
    #
    # 2026-09-07 对整批登记库的实测表明，4,469 个已存摘要中，有 4,303 个可按现行表示规则复现，另有 166 个可按 `k1` 复现，这 166 个全部来自 `us_equities_panel`。全部 4,469 个摘要在存储时都没有前缀。把无前缀直接解释为 `k1`，就会误报那 4,303 条记录的表示规则发生了变化，导致随后针对其中任一条记录登记的下一个检查点遭到拒绝。
    """A bare digest says only that it predates the stamp, and every stored row is bare.

    Measured across the fleet 2026-09-07: 4,303 of the 4,469 stored digests reproduce under
    the current rendering and 166 - all `us_equities_panel`'s - under `k1`, and all 4,469 are
    stored without a prefix. Reading bare as `k1` declared a rendering change on the 4,303
    where there was none, which refused the next checkpoint registered against any of them.
    """
    assert key_digest_rendering("0adbebe7d4b67c11") is None


def test_a_bare_digest_is_identified_by_recomputing_it() -> None:
    # 中文说明
    # 用实际测量取代假设：按两种规则分别对键计算摘要，再比较结果。
    """The measurement that replaces the assumption: digest the keys both ways and see."""
    keys = _keys(pl.Date)
    current = key_digest_value(coverage_key_digest(keys))
    legacy = key_digest_value(coverage_key_digest(keys, rendering=LEGACY_KEY_DIGEST_RENDERING))
    assert current != legacy, "the two renderings must actually differ on this fixture"
    assert key_digest_rendering(current, expected_keys=keys) == KEY_DIGEST_RENDERING
    assert key_digest_rendering(legacy, expected_keys=keys) == LEGACY_KEY_DIGEST_RENDERING


def test_a_bare_digest_of_other_keys_stays_unidentified() -> None:
    # 中文说明
    # 两种规则都无法重现该摘要，说明它包含的键本来就不同，这是另一类问题。
    """Neither rendering reproduces it, so it holds different keys - a different question."""
    assert key_digest_rendering("0adbebe7d4b67c11", expected_keys=_keys(pl.Date)) is None


def test_the_same_keys_digest_alike_across_temporal_dtypes() -> None:
    # 中文说明
    # 验证引入这套表示规则所需的规范化仍在发挥作用。
    #
    # 表示同一时点的 `Date` 和 `Datetime("ms")` 应当属于同一个键集。`_canonical_key_column` 在类型转换前先规范化，正是因为它们在早期实现中会得到不同摘要。
    """The normalization the rendering exists for, still doing its job.

    A `Date` and a `Datetime("ms")` of the same instant are one key set, and the whole reason
    `_canonical_key_column` normalizes before casting is that they used to digest differently.
    """
    as_date = evaluate_prediction_coverage(_keys(pl.Date), _predictions(pl.Date))
    as_datetime = evaluate_prediction_coverage(
        _keys(pl.Datetime("ms")), _predictions(pl.Datetime("ms"))
    )
    assert as_date.expected_key_digest == as_datetime.expected_key_digest


class TestComparingAcrossRenderingsIsAnError:
    def test_one_rendering_compares_fine(self) -> None:
        require_comparable_key_digests(["k2:aaaa", "k2:bbbb"], what="a population")

    def test_a_mix_is_refused(self) -> None:
        # 中文说明
        # 检查此前悄然出现的不相等，现在应将它报告为错误。
        """The silent inequality this converts into an error."""
        with pytest.raises(ValueError, match=r"spans coverage-key renderings \['k1', 'k2'\]"):
            require_comparable_key_digests(["k2:aaaa", "k1:bbbb"], what="a population")

    def test_a_bare_digest_alone_makes_no_claim(self) -> None:
        # 中文说明
        # 如果没有原始键，就无法进行实际核验，依靠猜测会让现有整批登记库遭到拒绝。
        """Without the keys there is nothing to measure, and guessing refuses the fleet."""
        require_comparable_key_digests(["k2:aaaa", "0adbebe7d4b67c11"], what="a population")

    def test_a_bare_digest_is_refused_once_the_keys_identify_it(self) -> None:
        # 中文说明
        # 有了原始键，就能确认同样的两个摘要确实反映表示规则发生了变化，并给出相应提示。
        """With the keys in hand the same pair is a genuine rendering change, and says so."""
        keys = _keys(pl.Date)
        legacy = key_digest_value(coverage_key_digest(keys, rendering=LEGACY_KEY_DIGEST_RENDERING))
        with pytest.raises(ValueError, match=r"spans coverage-key renderings \['k1', 'k2'\]"):
            require_comparable_key_digests(
                [coverage_key_digest(keys), legacy], what="a population", expected_keys=keys
            )

    def test_a_bare_digest_of_the_current_rendering_compares_fine(self) -> None:
        # 中文说明
        # 回归情形：实际运行的登记库有 4,303 条这样的记录，其中没有一条发生过表示规则变化。
        """The regression: 4,303 fleet rows are this, and none of them is a rendering change."""
        keys = _keys(pl.Date)
        require_comparable_key_digests(
            [coverage_key_digest(keys), key_digest_value(coverage_key_digest(keys))],
            what="a population",
            expected_keys=keys,
        )

    def test_nulls_and_blanks_are_not_a_rendering(self) -> None:
        # 中文说明
        # 缺少摘要应另行报告，本项检查不应因此抛出异常。
        """A row with no digest is a different complaint, and one this must not raise for."""
        require_comparable_key_digests(["k2:aaaa", None, ""], what="a population")


def test_a_rendering_change_within_a_training_run_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 此处的错误拆分危害最大：同一次训练的两个检查点本应遵循同一份约定。
    #
    # 如果下游按评估资格给一次训练的检查点分组，原本同一份约定会被误认为两份。由于被拆出的两组在每个维度上都相同，分别对每组进行维度检查也发现不了问题。
    """Where the split would do the most damage: two checkpoints of one run, one contract.

    A consumer grouping a training run's checkpoints by eligibility would see two contracts
    where there is one, and the dimension check on each group cannot catch it because the two
    halves agree on every dimension.
    """
    training_hash = register_training_run(
        CASE_STUDY,
        {
            "identity_version": 2,
            "execution_tier": "canonical",
            "family": "linear",
            "label": LABEL,
            "seed": 42,
            "config_name": "ridge_default",
            "computation": {"model": {"class": "Ridge"}},
        },
        case_dir=tmp_path,
    )

    def publish(checkpoint: int) -> str:
        return register_prediction_set(
            CASE_STUDY,
            training_hash,
            checkpoint_kind="epoch",
            checkpoint_value=checkpoint,
            split="validation",
            predictions=_predictions(pl.Date),
            expected_keys=_keys(pl.Date),
            case_dir=tmp_path,
        )

    publish(1)
    publish(2)  # 按相同表示规则登记第二个检查点属于正常行为。

    # 将已存储的摘要改写成同一批键采用旧规则时的摘要，再登记第三个检查点。这正好复现了表示规则发生变化后原有记录留下的状态。
    _rewrite_stored_digests(
        tmp_path,
        training_hash,
        key_digest_value(
            coverage_key_digest(_keys(pl.Date), rendering=LEGACY_KEY_DIGEST_RENDERING)
        ),
    )
    with pytest.raises(ValueError, match="spans coverage-key renderings"):
        publish(3)


def test_a_checkpoint_joins_siblings_written_before_the_stamp(tmp_path: Path) -> None:
    # 中文说明
    # 从整批登记库的实际情况复现这项保护检查曾经引入的回归。
    #
    # 九个登记库中的全部 4,469 条覆盖记录都写在加入表示版本标记之前，所以全都没有前缀，其中 4,303 条本来就使用今天的规则。若把无前缀误判为规则已改变，随后针对其中任意一条登记检查点都将被拒绝，这会影响每一次重跑和每一次恢复的参数扫描。
    """The regression this guard caused, as the fleet meets it.

    Every one of the 4,469 coverage rows in the nine registries was written before the
    rendering was stamped, so every one is bare - and 4,303 of them under the rendering in
    force today. Reading bare as a changed rendering refused the next checkpoint registered
    against any of them, which is every re-run and every resumed sweep.
    """
    training_hash = register_training_run(
        CASE_STUDY,
        {
            "identity_version": 2,
            "execution_tier": "canonical",
            "family": "linear",
            "label": LABEL,
            "seed": 42,
            "config_name": "ridge_default",
            "computation": {"model": {"class": "Ridge"}},
        },
        case_dir=tmp_path,
    )

    def publish(checkpoint: int) -> str:
        return register_prediction_set(
            CASE_STUDY,
            training_hash,
            checkpoint_kind="epoch",
            checkpoint_value=checkpoint,
            split="validation",
            predictions=_predictions(pl.Date),
            expected_keys=_keys(pl.Date),
            case_dir=tmp_path,
        )

    first = publish(1)
    _rewrite_stored_digests(
        tmp_path, training_hash, key_digest_value(coverage_key_digest(_keys(pl.Date)))
    )
    assert publish(2) != first
    assert publish(1) == first, "and re-registering the same checkpoint is still idempotent"


def _rewrite_stored_digests(case_dir: Path, training_hash: str, digest: str) -> None:
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(case_dir / "run_log" / "registry.db")) as db:
        db.execute(
            "UPDATE prediction_coverage SET expected_key_digest = ? "
            "WHERE prediction_hash IN (SELECT prediction_hash FROM prediction_sets "
            "WHERE training_hash = ?)",
            (digest, training_hash),
        )
        db.commit()
