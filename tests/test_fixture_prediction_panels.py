# 中文说明
# 对于同一个（数据划分，标签）组合，两个预测产物应对照同一组实际结果评分。
#
# `us_equities_panel` 的 `(validation, fwd_ret_1d)` 随库提供七个产物，分为两组。四个 `gbm` 产物覆盖 8 个标的，以 `Float32` 保存目标值。三个 `linear` 产物覆盖 56 个标的，以 `Float64` 保存目标值。在两组共有的 5,212 个键上，它们记录的实际目标值相差 2.6e-08，是 `14_latent_factors/09_case_study_insights::paired_daily_ic` 拒绝配对时所用阈值 1e-10 的 260 倍。
#
# 要使这一差异不影响评分，必须同时满足两个条件，此前只有一个被明确写出。第一，同组各产物在相同键上记录的实际目标值必须完全一致，否则即使覆盖广度和键的检查全部通过，相同键上的两条预测流也会对照不同的实际结果评分。第二，笔记本按指标排名选出的产物必须属于 `tests/fixtures/seed_results.py` 用来生成合成数据集的那一组，否则监督学习一侧和潜在因子一侧比较的就是不同的横截面。
#
# 目前第二个条件成立，是因为四个 gbm 产物的排名都高于三个 linear 产物。这取决于指标的实际取值，没有任何显式声明保证这一顺序。这里直接检查第二个条件，一旦它失效，这项测试就会报错，无须等到 `ch14-15` 失败时才看到一条对上述两个条件都只字未提的报错信息。
"""Two prediction artifacts of one (split, label) are scored against one outcome.

`us_equities_panel` `(validation, fwd_ret_1d)` ships seven artifacts in two clusters:
four `gbm` over 8 symbols storing the target as `Float32`, three `linear` over 56
storing it as `Float64`. Over the 5,212 keys they share they disagree on the realized
target by 2.6e-08 - 260 times the 1e-10 at which
`14_latent_factors/09_case_study_insights::paired_daily_ic` rejects a pair.

Two things have to hold for that to be harmless, and only one of them was ever written
down. Within a cluster the artifacts must agree exactly, or two streams on the same keys
are scored against different outcomes while every breadth and key check passes. And the
artifact a notebook selects by metric rank has to sit on the cluster
`tests/fixtures/seed_results.py` seeded its synthetic sets onto, or the supervised side
and the latent side are comparing different cross-sections.

The second currently holds by four gbm artifacts outranking three linear ones, which is
a property of the metrics rather than of anything declared. It is
checked here so that the day it stops holding arrives as this test rather than as
`ch14-15` red with a message about neither.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tests.fixture_registry import (
    choose_reference_panel,
    panel_signature,
    prediction_panels,
    within_panel_target_gap,
)


def _case_studies(intermediates_dir: Path | None) -> list[Path]:
    if intermediates_dir is None:
        pytest.skip("no test-data intermediates on this checkout")
    return sorted(
        entry
        for entry in intermediates_dir.iterdir()
        if (entry / "run_log" / "registry.db").is_file()
    )


def test_artifacts_on_one_panel_agree_on_the_realized_target(intermediates_dir):
    # 中文说明
    # 要求完全相同。它们使用相同的键，所以任何差距都意味着实际结果有两个版本。
    """Exactly, not nearly. They carry the same keys, so any gap is two outcomes."""
    disagreements = []
    for case_dir in _case_studies(intermediates_dir):
        for (split, label), group in prediction_panels(case_dir).items():
            for panel in group["panels"]:
                if len(panel["entries"]) < 2:
                    continue
                gap = within_panel_target_gap(panel)
                if gap:
                    disagreements.append(
                        f"{case_dir.name} ({split}, {label}) {panel['families']} "
                        f"{panel['entities']} entities: {gap:.3e} across {panel['hashes']}"
                    )
    assert not disagreements, (
        "artifacts on one cross-section disagree on the target:\n  " + "\n  ".join(disagreements)
    )


def test_the_top_ranked_artifact_sits_on_the_panel_the_seeder_aligns_to(intermediates_dir):
    # 中文说明
    # 如果某组测试数据包含两个横截面，最终选中的应当是用来生成合成数据的那个。
    #
    # `09_case_study_insights` 根据 `ic_mean_daily` 的排名选择监督模型一侧的面板，再与预先生成的潜在因子面板连接。`_reference_panels` 以最多产物共用的那一组面板为基础。如果排名第一的产物落在另一组，双方的实际目标值会有 2.6e-08 的差距，笔记本就会拒绝继续。
    """Where a group ships two cross-sections, the selected one is the seeded one.

    `09_case_study_insights` picks its supervised side by `ic_mean_daily` rank and joins
    it against the seeded latent panel. `_reference_panels` seeds onto the cluster the
    most artifacts share; if the rank leader is on the other cluster, the two sides are
    joined across a 2.6e-08 target gap and the notebook refuses.
    """
    misaligned = []
    for case_dir in _case_studies(intermediates_dir):
        panels_by_group = prediction_panels(case_dir)
        db = sqlite3.connect(f"file:{case_dir / 'run_log' / 'registry.db'}?mode=ro", uri=True)
        try:
            for (split, label), group in panels_by_group.items():
                if len(group["panels"]) < 2:
                    continue
                ranked = None
                best = None
                for panel in group["panels"]:
                    for entry in panel["entries"]:
                        row = db.execute(
                            "SELECT ic_mean_daily FROM prediction_metrics WHERE prediction_hash = ?",
                            (entry["prediction_hash"],),
                        ).fetchone()
                        if row is None or row[0] is None:
                            continue
                        if best is None or float(row[0]) > best:
                            best = float(row[0])
                            ranked = panel
                if ranked is None or ranked["is_reference"]:
                    continue
                reference = next(p for p in group["panels"] if p["is_reference"])
                misaligned.append(
                    f"{case_dir.name} ({split}, {label}): rank leader is on the "
                    f"{ranked['entities']}-entity {ranked['families']} panel, the seeder aligns to "
                    f"the {reference['entities']}-entity {reference['families']} one; the two "
                    f"disagree on the target by {group['cross_panel_target_gap']:.3e}"
                )
        finally:
            db.close()
    assert not misaligned, (
        "a notebook selecting by metric rank would join across two cross-sections:\n  "
        + "\n  ".join(misaligned)
    )


# --- 使用刻意构造的不合规测试数据检验上述机制 ---
#
# 以上两项检查对仓库已提交的测试数据都能通过，单凭这一点无法证明它们真能检测问题。下面分别构造它们应当拦截的两种状态。

SCHEMA = """
CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, family TEXT, label TEXT);
CREATE TABLE prediction_sets (prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT);
CREATE TABLE prediction_metrics (prediction_hash TEXT PRIMARY KEY, ic_mean_daily REAL);
"""


def _panelled_case(tmp_path, artifacts):
    # 中文说明
    # 这个案例研究分发的*产物*由 (hash, family, symbols, targets, ic) 描述，依次为哈希、模型家族、标的、目标值和信息系数。
    #
    # 案例数据位于独立的中间产物根目录下，不直接放在 ``tmp_path`` 中。遍历整份测试数据的检查会从传入的根目录开始访问其中每个案例研究，而 ``tmp_path.parent`` 是整次会话中所有 pytest 测试共用的临时目录。过去将该目录作为根目录，使本测试会读到其他测试刚写的任意文件。在 CI 上，它碰巧读到了 ``test_fixture_registry_prune.py`` 刻意截断的 parquet 文件，因而在这里抛出 `ComputeError`。
    """A case study shipping *artifacts*: (hash, family, symbols, targets, ic).

    Under an intermediates root of its own, not directly under ``tmp_path``. The
    fixture-wide checks take the root and walk every case study in it, and
    ``tmp_path.parent`` is the session-wide temp directory pytest shares with every
    other test - so passing that root made this test read whatever another test had
    just written, which in CI was a deliberately truncated parquet from
    ``test_fixture_registry_prune.py`` and a `ComputeError` here.
    """
    import datetime

    import polars as pl

    tmp_path = tmp_path / "intermediates" / "case_study"
    (tmp_path / "run_log").mkdir(parents=True)
    db = sqlite3.connect(str(tmp_path / "run_log" / "registry.db"))
    db.executescript(SCHEMA)
    for prediction_hash, family, symbols, targets, ic in artifacts:
        db.execute(
            "INSERT INTO training_runs VALUES (?,?,?)",
            (f"t_{prediction_hash}", family, "fwd_ret_1d"),
        )
        db.execute(
            "INSERT INTO prediction_sets VALUES (?,?,?)",
            (prediction_hash, f"t_{prediction_hash}", "validation"),
        )
        db.execute("INSERT INTO prediction_metrics VALUES (?,?)", (prediction_hash, ic))
        directory = tmp_path / "run_log" / "predictions" / prediction_hash
        directory.mkdir(parents=True)
        pl.DataFrame(
            {
                "symbol": symbols,
                "timestamp": [datetime.date(2020, 1, 1 + i) for i in range(len(symbols))],
                "prediction": [0.1 * i for i in range(len(symbols))],
                "actual": targets,
            }
        ).write_parquet(directory / "predictions.parquet")
    db.commit()
    db.close()
    return tmp_path


def test_the_within_panel_check_catches_two_outcomes_on_one_cross_section(tmp_path):
    case_dir = _panelled_case(
        tmp_path,
        [
            ("aaaa", "gbm", ["A", "B"], [1.0, 2.0], 0.3),
            ("bbbb", "gbm", ["A", "B"], [1.0, 2.5], 0.2),
        ],
    )
    panels = prediction_panels(case_dir)[("validation", "fwd_ret_1d")]["panels"]
    assert len(panels) == 1
    assert within_panel_target_gap(panels[0]) == pytest.approx(0.5)


def test_the_alignment_check_catches_a_rank_leader_off_the_seeded_panel(tmp_path):
    # 中文说明
    # 两个产物共用一张面板，另一个使用另一张面板，恰好是这个单独的产物排在首位。
    """Two artifacts on one panel, one on another, and the outlier ranks first."""
    case_dir = _panelled_case(
        tmp_path,
        [
            ("aaaa", "gbm", ["A", "B"], [1.0, 2.0], 0.1),
            ("bbbb", "gbm", ["A", "B"], [1.0, 2.0], 0.2),
            ("cccc", "linear", ["A", "B", "C"], [1.0, 2.0, 3.0], 0.9),
        ],
    )
    with pytest.raises(AssertionError, match="join across two cross-sections"):
        test_the_top_ranked_artifact_sits_on_the_panel_the_seeder_aligns_to(case_dir.parent)


def test_the_seeder_and_the_check_read_one_panel_rule(tmp_path):
    # 中文说明
    # `seed_results` 必须选中本文件称作参考面板的那张面板。
    #
    # 如果把“先选产物数最多的组，再选面板最大的组，最后选哈希最小的组”实现两遍，两套实现终会出现分歧。而且这种分歧不易察觉，只会表现为预先生成的数据集再也无法与复制的数据集连接。
    """`seed_results` must pick the same panel this file calls the reference one.

    Two implementations of "most artifacts, then largest, then lowest hash" would drift,
    and the drift is invisible: the seeded sets simply stop being joinable with the
    copied ones.
    """
    from tests.fixtures import seed_results

    assert seed_results.choose_reference_panel is choose_reference_panel
    assert seed_results.panel_signature is panel_signature
