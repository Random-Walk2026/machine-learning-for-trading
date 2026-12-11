# 中文说明
# 横截面缓存必须返回与重新计算相同的结果，并且不得跨标签复用结果。
#
# `undercovered_prediction_members` 每检查一个成员，都会请求一次同样的已声明横截面，
# 再根据同一个特征面板收窄其范围。这两步的结果都与成员无关。
# 在 `nasdaq100_microstructure` 上，需要对照一份含 9.6M 行的声明检查 784 个成员：
# 每个成员都要花 5.9 s 重建横截面，再花 2.3 s 收窄范围，而读取该成员自身的预测只需 0.14 s。
# 缓存两步的结果后，遍历每个成员的时间从 11.0 s 降至不足
# 4 s，省去了该函数在扫描开始前所耗 8,608 s 中的大部分时间。
#
# 只有命中与未命中返回的结果完全一致，缓存才有价值。缓存可能引入的一种错误是：
# 命中了某个键，但该键不足以唯一确定结果。因此，这些测试将缓存结果与
# 重新计算的结果进行比较，并检查共用同一面板对象的两个标签不会误用对方的结果。
# `test_cross_section_coverage.py` 为每个测试创建一个新的 `tmp_path`，
# 因此其中的每个键都没有缓存，这些行为也就都没有得到检验。
"""The cross-section memos must return what recomputing returns, and must not cross labels.

`undercovered_prediction_members` asks for the same declared cross-section once per member
it checks, and narrows it against the same feature panel each time. Neither answer depends
on the member. On `nasdaq100_microstructure` that was 784 members against a 9.6M-row
declaration: 5.9 s to rebuild it and 2.3 s to re-narrow it, per member, against 0.14 s to
read the member's own predictions. Caching both cut the walk from 11.0 s a member to under
4 s, which is most of the 8,608 s that function spent before a sweep could start.

A memo is only worth having if a hit is indistinguishable from a miss, and the failure it
invites is a hit on a key that does not determine the answer. So these tests compare a
cached answer against a recomputed one, and check that two labels sharing one panel object
do not answer for each other. `test_cross_section_coverage.py` builds a fresh `tmp_path` per
test, so every key there is cold and none of this is exercised by it.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils import coverage as cov
from case_studies.utils.coverage import (
    _clear_cross_section_cache,
    check_prediction_cross_section,
    declared_cross_section,
)

LABEL = "fwd_ret_1d"
OTHER = "fwd_ret_5d"
FOLDS = [
    {"fold": 0, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 10)},
    {"fold": 1, "val_start": dt.date(2020, 1, 13), "val_end": dt.date(2020, 1, 17)},
]
SESSIONS = [dt.datetime(2020, 1, d, 16, 0) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
UNIVERSE = ("AAA", "BBB", "CCC")

KEYS = ["fold", "entity", "session"]


@pytest.fixture(autouse=True)
def clean_memo():
    _clear_cross_section_cache()
    yield
    _clear_cross_section_cache()


@pytest.fixture(autouse=True)
def declared(monkeypatch):
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: list(FOLDS))
    monkeypatch.setattr(cv_window, "_holdout_window", lambda cs: None)


def _write_label(case_dir: Path, label: str, universe=UNIVERSE) -> None:
    labels = case_dir / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, label: 0.01 * i}
            for i, ts in enumerate(SESSIONS)
            for sym in universe
        ]
    ).write_parquet(labels / f"{label}.parquet")


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    _write_label(tmp_path, LABEL)
    return tmp_path


def _sorted(frame: pl.DataFrame) -> pl.DataFrame:
    # 声明通过对惰性扫描的结果调用 `unique()` 构建，不同调用之间的行顺序不稳定。
    # 只要包含相同的行，两个结果就是相同的。因此，直接比较数据框可能仅仅因为
    # 毫无实际意义的行序差异而失败。
    return frame.sort(KEYS)


def test_a_cached_cross_section_holds_what_recomputing_holds(case_dir):
    first = declared_cross_section("cs", LABEL, case_dir=case_dir)
    cached = declared_cross_section("cs", LABEL, case_dir=case_dir)
    assert cached is first, "second call did not hit the memo"

    _clear_cross_section_cache()
    recomputed = declared_cross_section("cs", LABEL, case_dir=case_dir)
    assert recomputed is not first
    assert _sorted(cached).equals(_sorted(recomputed))


def test_two_labels_on_one_case_dir_do_not_answer_for_each_other(case_dir):
    # BBB 没有 `fwd_ret_5d` 标签，因此两份声明的实体集合不同。如果缓存键
    # 不包含标签，查询第二个标签时就会返回第一个标签的结果，
    # 把缺失的证券代码误报为已覆盖。
    _write_label(case_dir, OTHER, universe=("AAA", "CCC"))
    first = declared_cross_section("cs", LABEL, case_dir=case_dir)
    other = declared_cross_section("cs", OTHER, case_dir=case_dir)
    assert set(first["entity"].unique()) == set(UNIVERSE)
    assert set(other["entity"].unique()) == {"AAA", "CCC"}


def test_a_rewritten_label_artifact_is_picked_up_after_a_clear(case_dir):
    before = declared_cross_section("cs", LABEL, case_dir=case_dir)
    assert set(before["entity"].unique()) == set(UNIVERSE)
    _write_label(case_dir, LABEL, universe=("AAA",))
    _clear_cross_section_cache()
    after = declared_cross_section("cs", LABEL, case_dir=case_dir)
    assert set(after["entity"].unique()) == {"AAA"}


def _predictions(symbols=UNIVERSE) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, "fold_id": 0 if ts.day <= 10 else 1, "prediction": 0.5}
            for ts in SESSIONS
            for sym in symbols
        ]
    )


def _panel(symbols=UNIVERSE) -> pl.DataFrame:
    return pl.DataFrame([{"entity": sym, "session": ts} for ts in SESSIONS for sym in symbols])


def test_the_panel_memo_reports_what_an_uncached_call_reports(case_dir):
    # 收窄后的横截面以面板对象为缓存键，因此，对照同一面板检查第二个成员时，
    # 所得 `achievable` 必须与第一个成员相同，也必须与无缓存时的调用结果相同。
    # 实际遍历中就有这样的两个成员，唯一区别在于各自交付的预测。
    panel = _panel()
    whole = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )
    partial = check_prediction_cross_section(
        _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )
    _clear_cross_section_cache()
    cold = check_prediction_cross_section(
        _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )
    assert partial.accountable_coverage == cold.accountable_coverage
    # 缓存也没有让第二个成员得到与第一个成员相同的覆盖率：面板提供了全部三个标的，
    # 而第二个成员只对其中三分之二给出了预测。
    assert whole.accountable_coverage == pytest.approx(1.0)
    assert partial.accountable_coverage == pytest.approx(2 / 3)


def test_a_different_panel_is_not_served_the_first_panels_answer(case_dir):
    # 案例研究、标签和折都相同，面板不同。较宽的面板能覆盖声明中的更多组合，
    # 因此 `achievable` 会随之改变。如果两个面板错误地复用了同一缓存条目，
    # 这里就会暴露问题。
    narrow = _panel(symbols=("AAA",))
    wide = _panel()
    on_narrow = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=case_dir, input_panel=narrow
    )
    on_wide = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=case_dir, input_panel=wide
    )
    assert on_narrow.achievable == len(SESSIONS)
    assert on_wide.achievable == len(SESSIONS) * len(UNIVERSE)


def test_an_entry_built_from_another_panel_is_not_used(case_dir):
    # 中文说明
    # 单独测试这道防护，不依赖通常已足以防止同类错误的缓存键。
    #
    # 有两道防护可避免把一个面板的键集交给另一个面板：以 `id(input_panel)` 为缓存键，
    # 并用 `is` 检查缓存的数据框。任何一道防护单独生效就已足够，因此移除其中任何一道，
    # 上面两个测试仍会通过，合起来也无法单独验证任何一道防护。必须能独立生效的是 `is`
    # 检查，因为对象的 id 只在存活对象之间唯一。面板被回收后，
    # 其 id 可在下次分配时复用，此时缓存键便可能匹配到一个从未用于构建该条目的面板。
    #
    # 这种冲突无法按需触发，因此测试会在本次调用算出的键下手动植入一个条目，
    # 其中存放另一个面板和一组故意设错的键。如果返回该条目，
    # 就会把实际可覆盖的三个证券代码误报为只有一个可覆盖。
    """The guard, tested apart from the key that usually makes it unnecessary.

    Two things stop one panel's keys being handed to another: `id(input_panel)` is the key,
    and there is an `is` check on the stored frame. Either alone is enough, so removing either
    one leaves the two tests above green and the pair is not coverage of either. The `is`
    check is the one that has to hold on its own, because an id is unique only among LIVE
    objects: a panel that is collected frees its id for the next allocation, and the key
    would then match a panel the entry was never built from.

    That collision cannot be provoked on demand, so the entry is planted instead - under the
    key this call computes, holding a different panel and a deliberately wrong key set.
    Serving it would report one symbol reachable where three are.
    """
    wide = _panel()
    narrow = _panel(symbols=("AAA",))
    first = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=case_dir, input_panel=wide
    )
    assert first.achievable == len(SESSIONS) * len(UNIVERSE)

    (key,) = list(cov._PANEL_KEYS_CACHE)
    wrong = cov._PANEL_KEYS_CACHE[key][1].filter(pl.col("entity") == "AAA")
    cov._PANEL_KEYS_CACHE[key] = (narrow, wrong)

    again = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=case_dir, input_panel=wide
    )
    assert again.achievable == first.achievable, (
        "the panel keys were taken from an entry built against a different panel"
    )


def test_the_memo_is_not_load_bearing_for_correctness(case_dir, monkeypatch):
    # 阴性对照：禁用两处缓存后，同样的调用必须给出同样的结果。
    # 否则，缓存就掩盖了结果差异，而非仅仅省去重复计算。
    panel = _panel()
    cached = check_prediction_cross_section(
        _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )

    class _NeverStores(dict):
        def __setitem__(self, key, value):  # noqa: D105
            return None

    monkeypatch.setattr(cov, "_CROSS_SECTION_CACHE", _NeverStores())
    monkeypatch.setattr(cov, "_PANEL_KEYS_CACHE", _NeverStores())
    uncached = check_prediction_cross_section(
        _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )
    assert cached.accountable_coverage == uncached.accountable_coverage
    assert cached.achievable == uncached.achievable
    assert cached.per_fold == uncached.per_fold


def test_one_panel_across_two_decision_axes_does_not_reuse_the_first(case_dir):
    # 中文说明
    # 收窄决策时间轴也会收窄 `want`，因此按一条时间轴收窄的结果不适用于另一条。
    # 仅绕过声明缓存不足以防止这一问题：可覆盖组合的缓存在范围收窄之后生效，
    # 仍可能返回使用完整时间轴的调用留下的条目。
    #
    # 第一次调用将时间轴限制为第 0 折的交易日，第二次调用则查询完整时间轴，
    # 但预测只覆盖上述交易日。如果复用缓存条目，未评分的那一半就会被报告为
    # 无法覆盖，结果看起来就像实现了完整覆盖。
    """A narrowed decision axis narrows `want`, so the narrowing built on one is wrong for
    the other. Bypassing only the declaration memo does not cover this: the reachable memo
    sits after the narrowing and would answer from the entry the full-axis call left.

    The first call restricts the axis to fold 0's sessions, and the second asks about the
    full axis with predictions that cover only those sessions. A reused entry reports the
    unscored half as unreachable, which reads as complete coverage.
    """
    first_week = [ts for ts in SESSIONS if ts.day <= 10]
    panel = _panel()
    restricted = check_prediction_cross_section(
        _predictions(),
        "cs",
        LABEL,
        case_dir=case_dir,
        input_panel=panel,
        decision_axis=pl.Series("session", first_week),
    )
    assert restricted.achievable == len(first_week) * len(UNIVERSE)

    full = check_prediction_cross_section(
        _predictions(),
        "cs",
        LABEL,
        case_dir=case_dir,
        input_panel=panel,
    )
    assert full.achievable == len(SESSIONS) * len(UNIVERSE), (
        "the full axis was served the restricted axis's narrowing"
    )


def test_two_registries_sharing_a_case_study_and_label_do_not_share_an_entry(tmp_path):
    # 中文说明
    # 单凭 `case_study` 无法确定注册表。预览版本写入自己的目录，读者的克隆副本又在另一个目录。
    # 两者对应相同的案例研究和标签，保存的标签文件却不同。
    # 因此，缓存键中包含标签文件的路径。
    """`case_study` does not identify a registry. A preview writes its own directory and a
    reader's clone is another, and both answer to the same case study and label while
    holding different label artifacts. The key carries the artifact path for that reason.
    """
    wide_dir = tmp_path / "wide"
    narrow_dir = tmp_path / "narrow"
    _write_label(wide_dir, LABEL, universe=UNIVERSE)
    _write_label(narrow_dir, LABEL, universe=("AAA",))
    panel = _panel()

    on_wide = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=wide_dir, input_panel=panel
    )
    on_narrow = check_prediction_cross_section(
        _predictions(), "cs", LABEL, case_dir=narrow_dir, input_panel=panel
    )
    assert on_wide.achievable == len(SESSIONS) * len(UNIVERSE)
    assert on_narrow.achievable == len(SESSIONS), (
        "the second registry was served the first registry's declaration"
    )
