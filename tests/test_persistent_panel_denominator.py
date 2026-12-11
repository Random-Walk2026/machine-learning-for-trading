# 中文说明
# 如果面板构建器拒绝纳入某个实体，模型就没有丢失过该实体，不能因此扣减模型的覆盖率。
#
# 只有 ``latent_factors/pca`` 配置使用 ``prepare_panel_data`` 而非 ``prepare_ragged_panel_data`` 构建面板。该构建器只纳入在当前折的训练窗口中至少有半数日期出现的实体。2026-09-14 在 ``etfs``/``fwd_ret_5d`` 上的实测表明，对训练规范中各折的十年滚动窗口重新应用这条规则，能在全部 8 折中的 8 折准确预测 pca 缺少哪些实体。对于实际纳入的实体，pca 在每折都覆盖了全部 166,372 对实体与交易时段组合中的 166,372 对。缺口完全来自实体维度，符合估计器声明的行为，并非模型成员的缺陷。
#
# 下面的测试验证两个方面：覆盖率的核算范围必须对 pca 相应缩小，同时又不能给漏预测留下漏洞。如果 pca 成员漏掉了它*确实纳入*的某个实体的一个交易时段，检查仍会失败。其他配置的核算范围一律不缩小。
"""A model whose panel builder refuses an entity never lost it, and must not be charged.

``latent_factors/pca`` is the only config built by ``prepare_panel_data`` rather than
``prepare_ragged_panel_data``, and that builder admits an entity only if it appears on at
least half the dates of the fold's training window. Measured on ``etfs``/``fwd_ret_5d``
2026-09-14, replaying the rule against the rolling ten-year fold windows in the training
spec predicts pca's missing entity set exactly on 8 of 8 folds, and within the entities it
does carry pca covers 166,372 of 166,372 pairs on every fold. The shortfall is entirely the
entity axis and it is the estimator's declared behaviour, not a defect in the member.

The tests below are the two halves of that: the narrowing must reach pca, and it must not
become a hole. A pca member that loses a session for an entity it *does* carry still fails,
and no other config is narrowed at all.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.coverage import check_prediction_cross_section
from case_studies.utils.notebook_contracts import _persistent_panel_entities
from case_studies.utils.persistent_panel import (
    PERSISTENT_PANEL_MODELS,
    eligible_persistent_entities,
)

LABEL = "fwd_ret_1d"
FOLDS = [
    {"fold": 0, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 10)},
    {"fold": 1, "val_start": dt.date(2020, 1, 13), "val_end": dt.date(2020, 1, 17)},
]
SESSIONS = [dt.datetime(2020, 1, d, 16, 0) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
TRAIN = [dt.datetime(2019, 12, d, 16, 0) for d in range(2, 22)]
UNIVERSE = ("AAA", "BBB", "SPARSE")
SPEC = json.dumps(
    {
        "computation": {
            "cv": {
                "folds": [
                    {
                        "fold": f["fold"],
                        "train_start": "2019-12-02T16:00:00",
                        "train_end": "2019-12-21T16:00:00",
                        "val_start": f["val_start"].isoformat(),
                        "val_end": f["val_end"].isoformat(),
                    }
                    for f in FOLDS
                ]
            }
        }
    }
)


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, LABEL: 0.01 * i}
            for i, ts in enumerate(SESSIONS)
            for sym in UNIVERSE
        ]
    ).write_parquet(labels / f"{LABEL}.parquet")
    return tmp_path


@pytest.fixture(autouse=True)
def declared(monkeypatch):
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: list(FOLDS))
    monkeypatch.setattr(cv_window, "_holdout_window", lambda cs: None)


def _panel() -> pl.DataFrame:
    # 中文说明
    # ``feature_panel_keys`` 返回的完整面板，包含训练数据和验证数据。
    #
    # ``SPARSE`` 在 20 个训练日期中只出现了 3 天，却出现在每个验证交易时段。因此，面板提供了该实体，构建器却拒绝纳入它。这正是此次修复针对的情况：提供给模型成员的标的未获其自身构建器接纳，如果把这项差额算作成员的缺失，就等于用它不可能覆盖的范围作分母。
    """The whole panel, train and validation, as ``feature_panel_keys`` returns it.

    ``SPARSE`` appears on 3 of the 20 training dates and on every validation session. So the
    panel offers it and the builder refuses it, which is the shape the fix is about: the
    member is offered a name its own builder will not admit, and charging it for the
    difference charges it for a denominator it cannot reach.
    """
    rows = [{"entity": sym, "session": ts} for ts in TRAIN for sym in ("AAA", "BBB")]
    rows += [{"entity": "SPARSE", "session": ts} for ts in TRAIN[:3]]
    rows += [{"entity": sym, "session": ts} for ts in SESSIONS for sym in UNIVERSE]
    return pl.DataFrame(rows)


def _predictions(symbols=UNIVERSE, sessions=SESSIONS) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, "fold_id": 0 if ts.day <= 10 else 1, "prediction": 0.5}
            for ts in sessions
            for sym in symbols
        ]
    )


def test_the_rule_admits_the_dense_entities_and_refuses_the_sparse_one():
    admitted = eligible_persistent_entities(_panel(), entity_col="entity", date_col="session")
    assert sorted(admitted.get_column("entity").to_list()) == ["AAA", "BBB"]


def test_ten_dates_is_the_floor_not_half_of_a_short_window():
    # 中文说明
    # ``max(int(n * min_coverage), 10)``：窗口包含五个日期时，一半取整后为 2，下限为 10。
    """``max(int(n * min_coverage), 10)``: on a five-date window half is 2, the floor is 10."""
    short = pl.DataFrame(
        [{"entity": "AAA", "session": ts} for ts in TRAIN[:5]]
        + [{"entity": "BBB", "session": TRAIN[0]}]
    )
    admitted = eligible_persistent_entities(short, entity_col="entity", date_col="session")
    assert admitted.is_empty()


def test_only_the_persistent_panel_models_are_narrowed():
    # 中文说明
    # 反向自检：这项豁免不得扩展到与 pca 同族的其他四个配置。
    """The negative selftest: the exemption must not reach pca's four siblings."""
    assert set(PERSISTENT_PANEL_MODELS) == {"pca"}
    for config in ("ipca", "cae", "sae", "sdf"):
        assert (
            _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config=config)
            is None
        )
    assert _persistent_panel_entities(SPEC, _panel(), family="gbm", config="pca") is None
    assert _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca") == {
        0: ["AAA", "BBB"],
        1: ["AAA", "BBB"],
    }


def test_a_spec_without_a_training_window_narrows_nothing():
    # 中文说明
    # 猜测窗口范围，就会用一个从未声明的分母来计算模型成员的覆盖率。
    """Guessing a window would charge the member against a denominator nobody declared."""
    spec = json.dumps({"computation": {"cv": {"folds": [{"fold": 0, "val_start": "2020-01-06"}]}}})
    assert _persistent_panel_entities(spec, _panel(), family="latent_factors", config="pca") is None


def test_a_member_missing_only_the_refused_entity_is_whole(case_dir):
    # 中文说明
    # 按完整面板计算，覆盖率为 2/3；按实际交给该成员的实体计算，覆盖率为 1.0。
    """Charged against the full panel this reads 2/3; against what it was handed, 1.0."""
    delivered = _predictions(symbols=("AAA", "BBB"))
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    unnarrowed = check_prediction_cross_section(delivered, "cs", LABEL, case_dir=case_dir)
    assert unnarrowed.coverage == pytest.approx(2 / 3)
    assert unnarrowed.never_scored == ("SPARSE",)

    report = check_prediction_cross_section(
        delivered, "cs", LABEL, case_dir=case_dir, eligible_entities=admitted
    )
    assert report.complete
    assert report.coverage == 1.0
    assert report.never_scored == ()


def test_a_session_lost_inside_an_admitted_entity_still_fails(case_dir):
    # 中文说明
    # 这个用例能判定缩小核算范围是否给漏预测留下了漏洞。
    """The case that decides whether this is a narrowing or a hole."""
    delivered = _predictions(symbols=("AAA", "BBB"), sessions=SESSIONS[:-2])
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    report = check_prediction_cross_section(
        delivered, "cs", LABEL, case_dir=case_dir, eligible_entities=admitted
    )
    assert not report.complete
    assert report.coverage < 1.0
    assert report.partially_scored == ("AAA", "BBB")


def test_an_entity_the_builder_admitted_and_the_member_dropped_still_fails(case_dir):
    # 中文说明
    # 把范围缩小到构建器接纳的实体集合，不等于把范围缩小到成员碰巧保留的实体集合。
    """Narrowing to the admitted set is not narrowing to what the member happens to carry."""
    delivered = _predictions(symbols=("AAA",))
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    report = check_prediction_cross_section(
        delivered, "cs", LABEL, case_dir=case_dir, eligible_entities=admitted
    )
    assert not report.complete
    assert report.never_scored == ("BBB",)


def test_the_memo_cannot_go_stale_against_a_narrowing(case_dir):
    # 中文说明
    # 这个问题曾使第一版修复悄无声息地失效。
    #
    # 那一版缓存了 ``reachable``，即把 ``want`` 限定在面板范围内的结果，缓存键则通过手工列举 ``want`` 的输入构造。``eligible_entities`` 不在其中，因此缩小范围后的调用读到了按完整实体维度生成的缓存条目，计算成员覆盖率时恰好又用上了刚被排除的分母。代码逻辑正确，数值却错了，而且没有抛出异常：在 ``etfs``/``fwd_ret_5d`` 上实测时，尽管范围已正确缩小，pca 的覆盖率仍报为 83.0%。
    #
    # 现在缓存的是 ``offered``，即面板中去重后的键。这些键只由面板决定，不受范围缩小的影响。因此，缓存的正确性由缓存内容本身保证，无须依赖人工维护的列表，两次调用的先后顺序也就不影响结果。测试对两种顺序都做了断言，因为手工绕过缓存的办法会在一种顺序下通过，在另一种顺序下失败。
    """The failure that made the first version of this fix silently do nothing.

    That version memoized ``reachable`` - ``want`` narrowed to the panel - against a key that
    enumerated ``want``'s inputs by hand. ``eligible_entities`` was not among them, so the
    narrowed call read an entry built on the full entity axis and reported the member against
    exactly the denominator the narrowing had just removed. Right code, wrong number, nothing
    raised: measured on ``etfs``/``fwd_ret_5d``, pca came back at 83.0% with the narrowing
    correctly in place.

    The memo now holds ``offered``, the panel's distinct keys, which is a function of the panel
    alone and cannot depend on any narrowing - so this is a property of the shape rather than
    of a list someone maintains, and the order of the two calls cannot matter. Both orders are
    asserted, because a hand-maintained bypass passes one of them and fails the other.
    """
    import case_studies.utils.coverage as cov

    panel = _panel()
    delivered = _predictions(symbols=("AAA", "BBB"))
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    def wide():
        return check_prediction_cross_section(
            delivered, "cs", LABEL, case_dir=case_dir, input_panel=panel
        ).accountable_coverage

    def narrow():
        return check_prediction_cross_section(
            delivered,
            "cs",
            LABEL,
            case_dir=case_dir,
            input_panel=panel,
            eligible_entities=admitted,
        ).accountable_coverage

    cov._clear_cross_section_cache()
    wide_first, narrow_second = wide(), narrow()
    cov._clear_cross_section_cache()
    narrow_first, wide_second = narrow(), wide()

    assert narrow_second == narrow_first == 1.0
    assert wide_second == wide_first == pytest.approx(2 / 3)


def test_the_guard_does_not_pull_torch_in():
    # 中文说明
    # 在没有 torch 的环境中，覆盖率检查也必须能够导入。
    #
    # ``case_studies/utils/latent_factors/__init__.py`` 有意无条件导入 ``torch``，使符号解析在 ml4t 库加载之前优先选用 torch 自带的 cudart。因此，从该包中导入任何内容都需要 torch。CI 的 ``test-unit`` 只安装所运行测试需要导入的依赖。为了让每次提交都能快速完成检查，它有意不安装 torch。因此，把这条规则放在 ``prepare_panel_data`` 旁边后，覆盖率检查和本文件在该环境中都无法导入，``ModuleNotFoundError: No module named 'torch'`` 在收集测试时就被报为错误，而非测试执行失败。
    #
    # 测试检查的是“是否导入了 torch”，而不直接阻止导入：scipy 会检查 ``sys.modules['torch']``，遇到 ``None`` 哨兵值时会抛出 ``AttributeError``。因此，直接阻止导入的测试会因为与待验证性质无关的原因而失败。
    """The coverage guard must stay importable where there is no torch.

    ``case_studies/utils/latent_factors/__init__.py`` imports ``torch`` unconditionally and
    deliberately, so torch's bundled cudart wins symbol resolution before the ml4t libraries
    load. Anything imported from under that package therefore requires torch. CI's
    ``test-unit`` installs the import surface of the tests it runs and nothing else - no
    torch, on purpose, to stay a fast per-commit gate - so putting this rule beside
    ``prepare_panel_data`` made both the guard and this file unimportable there, with
    ``ModuleNotFoundError: No module named 'torch'`` as a collection error rather than a
    failure.

    Checked as "was torch imported" rather than by blocking it: scipy inspects
    ``sys.modules['torch']`` and raises ``AttributeError`` on a ``None`` sentinel, so the
    blunt version of this test fails for a reason that has nothing to do with the property.
    """
    import subprocess
    import sys

    # 覆盖率检查采用延迟导入，因此探针必须用一个 pca 成员来*调用*它：仅导入模块不会执行内部的导入语句，无论该语句指向哪个包，检查都会通过。把导入目标改回依赖 torch 的包后，这项测试依然通过，由此发现了这个问题。
    probe = (
        "import sys, json, datetime as dt, polars as pl;"
        "from case_studies.utils.notebook_contracts import _persistent_panel_entities;"
        "train=[dt.datetime(2019,12,d,16,0) for d in range(2,22)];"
        "rows=[{'entity':e,'session':t} for t in train for e in ('AAA','BBB')];"
        "spec=json.dumps({'computation':{'cv':{'folds':["
        "{'fold':0,'train_start':'2019-12-02T16:00:00','train_end':'2019-12-21T16:00:00'}]}}});"
        "out=_persistent_panel_entities(spec, pl.DataFrame(rows),"
        " family='latent_factors', config='pca');"
        "assert out == {0: ['AAA','BBB']}, out;"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False", (
        "importing the coverage guard pulled torch in; it must not reach the latent_factors "
        f"package. stdout={out.stdout!r} stderr={out.stderr[-400:]!r}"
    )
