# 中文说明
# ``columns=`` 投影缩小了加载的列范围，但不能因此缩小所记录的标识所涵盖的范围。
#
# ``load_modeling_dataset`` 从连接后的数据帧得到 ``feature_names``。每次注册运行时，
# 该列表都会两次参与哈希计算：一次直接作为 ``computation.feature_names``，另一次
# 包含在 ``computation.input_data_spec`` 中，两者都在 ``training_hash_from_spec`` 的计算范围内。因此，
# 如果不作区分，调用方仅仅为了节省内存而从七十四列中选取七列，
# 就会改变该案例研究所有已注册运行的标识键，尽管读取的是相同的数据文件，
# 保留列中的值完全相同，算出的估计值也相同。
#
# ``build_modeling_input_lineage`` 已从另一个方向说明了同一条规则，解释了为什么
# 只有当 ``feature_dtype`` 取非默认值时才将其写入：如果某个键改变了
# 一个声明未变的案例研究的指纹，那么为该案例注册的每次运行
# 都会失效。
#
# 最后一个测试是对照。没有它，即使某个实现根本没有执行投影，
# 指纹比较也一样会通过，而这恰恰是设置该参数要避免的结果。
"""A ``columns=`` projection narrows the load and must not narrow the recorded identity.

``load_modeling_dataset`` derives ``feature_names`` from the joined frame, and that list is
hashed into every registered run twice: directly as ``computation.feature_names`` and again
inside ``computation.input_data_spec``, both of which ``training_hash_from_spec`` covers. So
a caller that asks for seven of seventy-four columns to save memory would, without this,
re-key every run its case study has registered - for a change that reads the same artifacts,
retains the same values in the columns it keeps, and computes the same estimate.

``build_modeling_input_lineage`` already states the rule for the same event in the other
direction, about why ``feature_dtype`` is written only when it is not the default: a key that
moves the fingerprint of a case study whose declaration did not change invalidates every run
registered against it.

The control is the last test. Without it, the fingerprint comparison would pass just as well
against an implementation that projects nothing at all, which is the outcome the parameter
exists to avoid.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml

from tests.test_column_projection_happens_in_the_scan import (  # noqa: F401
    CASE,
    FEATURES,
    TEMPORAL,
    seeded_case_study,
)

PROJECTION = ["beta", "latent_2"]


def _lineage(mds) -> dict:  # type: ignore[no-untyped-def]
    return mds.input_lineage


def test_a_projected_load_records_the_panels_feature_list_not_its_own(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    # 不仅列表成员要相同，顺序也要相同：用于计算指纹的数据由 json.dumps(..., sort_keys=True) 生成，
    # 它对字典键排序，却保留列表顺序，因此只要调整列表顺序，指纹就会改变。
    assert projected.panel_feature_names == full.feature_names


def test_a_projection_does_not_move_the_input_lineage_fingerprint(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    assert _lineage(projected)["feature_names"] == _lineage(full)["feature_names"]
    assert _lineage(projected)["fingerprint"] == _lineage(full)["fingerprint"]


def test_feature_names_still_describes_the_frame_the_caller_was_handed(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    # 中文说明
    # 两个列表描述的对象不同，在按投影加载时就能看出这种区别。
    """The two lists are different things, and the projected load is where that shows."""
    from utils.modeling import load_modeling_dataset

    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    assert set(projected.feature_names) == set(PROJECTION)
    assert set(projected.panel_feature_names) == set(FEATURES) | set(TEMPORAL)
    assert set(projected.feature_names) < set(projected.panel_feature_names)


def test_an_unprojected_load_records_exactly_what_it_always_did(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    # 中文说明
    # 不进行投影时，新字段必须不起作用，否则每个指纹都会改变。
    """The new field must be inert when nothing is projected, or it moves every fingerprint."""
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")

    assert full.panel_feature_names == full.feature_names
    assert _lineage(full)["feature_names"] == full.feature_names


def test_the_fingerprint_comparison_can_fail(seeded_case_study: Path) -> None:  # noqa: F811
    # 中文说明
    # 对照检验：记录的特征列表改变时，数据血缘指纹确实会改变。
    #
    # 没有这项对照，只要某个实现的指纹不随 ``feature_names`` 改变，
    # 它就能通过上面的相等性检查，即使它根本不执行投影。
    """Control: the lineage fingerprint does move when the recorded feature list moves.

    Without this, the equality above is satisfied by any implementation whose fingerprint is
    insensitive to ``feature_names``, including one that never projects.
    """
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    # 如果投影影响了标识，按投影加载时注册的就会是这个列表。
    projected.panel_feature_names = list(projected.feature_names)
    projected._input_lineage = None  # noqa: SLF001 - re-derive under the narrowed list

    assert projected.feature_names != full.feature_names
    assert _lineage(projected)["fingerprint"] != _lineage(full)["fingerprint"]


COLLIDING = "shared_name"


def _seed_colliding(tmp_path: Path) -> None:
    case_dir = tmp_path / CASE
    (case_dir / "config").mkdir(parents=True, exist_ok=True)
    (case_dir / "features").mkdir(exist_ok=True)
    (case_dir / "labels").mkdir(exist_ok=True)
    (case_dir / "config" / "setup.yaml").write_text(
        yaml.safe_dump(
            {
                "strategy_id": CASE,
                "labels": {"primary": "fwd_ret_1d", "buffer": "1D"},
                "evaluation": {
                    "n_splits": 2,
                    "train_size": "1Y",
                    "val_size": "6M",
                    "calendar": "NYSE",
                    "periods_per_year": 252,
                },
            }
        )
    )
    days = pl.date_range(date(2018, 1, 1), date(2021, 6, 30), interval="1d", eager=True)
    rows: dict[str, list] = {"timestamp": [], "symbol": []}
    for symbol in ("AAA", "BBB", "CCC"):
        rows["timestamp"].extend(days.to_list())
        rows["symbol"].extend([symbol] * len(days))
    frame = pl.DataFrame(rows)
    frame.with_columns([pl.lit(1.0).alias("beta"), pl.lit(2.0).alias(COLLIDING)]).write_parquet(
        case_dir / "features" / "financial.parquet"
    )
    frame.with_columns([pl.lit(3.0).alias("latent_2"), pl.lit(4.0).alias(COLLIDING)]).write_parquet(
        case_dir / "features" / "model_based.parquet"
    )
    frame.with_columns(pl.lit(0.01).alias("fwd_ret_1d")).write_parquet(
        case_dir / "labels" / "fwd_ret_1d.parquet"
    )


def test_a_name_carried_by_both_artifacts_is_refused_rather_than_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # polars 会给第二个同名列加上 ``_t`` 后缀，而在这里无法还原它的位置。
    #
    # 2026-09-11 检查了全部八个案例研究，均未发现这样的同名列。因此，遇到这种情况时，
    # 按投影加载会报错，以免注册一个与未投影加载时不同的标识。
    # 未投影的加载不受影响，因为它直接读取 ``feature_names``。
    """polars suffixes the second one ``_t``, and its position is not recoverable here.

    No case study has such a name - checked across all eight on 2026-09-11 - so a projected
    load refuses rather than registering an identity that differs from the unprojected load's.
    An unprojected load is unaffected, because it reads ``feature_names`` itself.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed_colliding(tmp_path)

    import utils.modeling as modeling
    from case_studies.utils import cv_window

    monkeypatch.setattr(modeling, "load_feature_spec", lambda *_args: {})
    monkeypatch.setattr(modeling, "load_label_spec", lambda *_args: {})
    monkeypatch.setattr(
        modeling,
        "resolve_storage_path",
        lambda _case_id, _spec, fallback: tmp_path / CASE / fallback,
    )
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    try:
        modeling.load_modeling_dataset(CASE, "fwd_ret_1d")  # 不进行投影时仍能正常加载

        with pytest.raises(ValueError, match=f"both carry.*{COLLIDING}"):
            modeling.load_modeling_dataset(CASE, "fwd_ret_1d", columns=["beta"])
    finally:
        cv_window._fold_splits.cache_clear()
        cv_window._load_setup_yaml.cache_clear()
