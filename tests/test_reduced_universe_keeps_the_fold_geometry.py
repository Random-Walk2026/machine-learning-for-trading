# 中文说明
# 缩减标的范围不能改变交叉验证各折的时间边界。
#
# ``load_modeling_dataset`` 根据标签数据框确定前向滚动验证各窗口的时间边界，
# ``generate_cv_splits`` 则从传入的数据框中读取去重后的时间戳。自从 #780 将
# ``max_symbols`` 的筛选下推到扫描阶段，传入的就是缩减后的数据框。预览运行本应是
# 标准运行的一个子集，结果两者使用的交易日历却不同。
#
# 下游各环节都没有随之调整。``canonical_window`` 始终读取完整的标签 parquet 文件，
# 因此 ``load_backtest_prices_for`` 按标准窗口截取价格，而预览运行的预测却包含
# 窗口之外的交易日。``Strategy._decision_weights`` 因此拒绝该决策产物，
# 报错称“决策产物包含回测价格网格之外的键”。2026-09-06 在
# cme_futures 上实测，使用全部 30 个品种时，第 0 折的验证窗口为
# 2019-01-03..2020-01-02，仅用五个品种预览时则为 2018-12-31..2019-12-30。由于两个窗口相差的那两个交易日，`cs-cme_futures`
# 在 `13_backtest` 阶段失败。
#
# 这里特意让被剔除的实体覆盖一些保留实体都没有的日期，从而使两条时间线不同。
# ``top_entities`` 保留行数最多的实体，因此历史记录较短的那个实体会被剔除，
# 而日历末段的日期恰好只出现在它的记录里。
"""A universe reduction must not move where the folds fall.

``load_modeling_dataset`` derives the walk-forward geometry from the label frame, and
``generate_cv_splits`` reads the unique timestamps of whatever frame it is handed. Since #780
pushed the ``max_symbols`` reduction into the scans, that frame was the reduced one, so a preview
got a different calendar from the canonical run it is supposed to be a subset of.

Nothing downstream follows the shift. ``canonical_window`` always reads the whole label parquet,
so ``load_backtest_prices_for`` windows prices on the canonical geometry while the preview's
predictions carry sessions outside it, and ``Strategy._decision_weights`` refuses the decision
artifact with "decision artifact contains keys outside the backtest price grid". Measured on
cme_futures on 2026-09-06: the full 30-product universe puts fold 0's validation window at
2019-01-03..2020-01-02, a five-product preview at 2018-12-31..2019-12-30, and `cs-cme_futures`
failed at `13_backtest` on the two sessions between them.

The reduction here is built so the dropped entity owns dates the kept ones do not, which is what
makes the two timelines differ. ``top_entities`` keeps the entities with the most rows, so the
short-history entity is the one that goes - and it is the one holding the tail of the calendar.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml

CASE = "reduction_geometry_cs"


def _seed(tmp_path: Path) -> None:
    case_dir = tmp_path / CASE
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "features").mkdir()
    (case_dir / "labels").mkdir()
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

    long_days = pl.date_range(date(2018, 1, 1), date(2021, 6, 30), interval="1d", eager=True)
    tail_days = pl.date_range(date(2021, 7, 1), date(2021, 12, 31), interval="1d", eager=True)

    rows: dict[str, list] = {"timestamp": [], "symbol": []}
    # 缩减时保留四个历史记录较长的实体，它们的记录均截至 2021 年年中。
    for symbol in ("AAA", "BBB", "CCC", "DDD"):
        rows["timestamp"].extend(long_days.to_list())
        rows["symbol"].extend([symbol] * len(long_days))
    # 缩减时剔除一个历史记录较短的实体，只有它覆盖最后六个月。
    rows["timestamp"].extend(tail_days.to_list())
    rows["symbol"].extend(["ZZZ"] * len(tail_days))

    frame = pl.DataFrame(rows)
    frame.with_columns(pl.lit(0.01).alias("fwd_ret_1d")).write_parquet(
        case_dir / "labels" / "fwd_ret_1d.parquet"
    )
    frame.with_columns(pl.lit(1.0).alias("feature")).write_parquet(
        case_dir / "features" / "financial.parquet"
    )


@pytest.fixture
def seeded_case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed(tmp_path)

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
    yield tmp_path
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()


def _windows(splits: list[dict]) -> list[tuple]:
    return [(s["fold"], s["val_start"], s["val_end"]) for s in splits]


def test_the_dropped_entity_really_does_shorten_the_timeline(seeded_case_study: Path) -> None:
    # 中文说明
    # 没有这项检查，即使测试数据在缩减前后毫无变化，下面的测试也可能通过。
    """Without this the test below could pass on a fixture where the reduction changes nothing."""
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    reduced = load_modeling_dataset(CASE, "fwd_ret_1d", max_symbols=4)

    entity = full.entity_cols[0]
    assert full.dataset[entity].n_unique() == 5
    assert reduced.dataset[entity].n_unique() == 4
    assert reduced.dataset["timestamp"].max() < full.dataset["timestamp"].max()


def test_a_reduced_load_keeps_the_full_universe_fold_geometry(seeded_case_study: Path) -> None:
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    reduced = load_modeling_dataset(CASE, "fwd_ret_1d", max_symbols=4)

    assert _windows(reduced.splits) == _windows(full.splits)


def test_a_reduced_load_agrees_with_the_window_the_backtest_prices_on(
    seeded_case_study: Path,
) -> None:
    # 中文说明
    # canonical_window 读取完整的标签 parquet 文件，预览运行的窗口必须落在相同的日期上。
    """canonical_window reads the label parquet whole; a preview has to land on the same dates."""
    from case_studies.utils.cv_window import canonical_window
    from utils.modeling import load_modeling_dataset

    reduced = load_modeling_dataset(CASE, "fwd_ret_1d", max_symbols=4)
    window = canonical_window(CASE, "fwd_ret_1d")

    assert window is not None
    starts = [s["val_start"].date() for s in reduced.splits]
    ends = [s["val_end"].date() for s in reduced.splits]
    assert (min(starts), max(ends)) == window
