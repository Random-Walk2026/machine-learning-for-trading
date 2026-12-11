# 中文说明
# 填充生成的分类预测集包含连续值 eval_actual。
#
# CI 夹具必须复现基准注册库中的一项不变条件：当且仅当某次训练的标签在该案例 ``setup.yaml`` 的 ``labels.classification_eval_label`` 中有声明时，其预测产物才包含 ``eval_actual``。统计全部九个注册库的 5,290 个线性模型产物发现，已声明标签的每个产物都有这一列，其余产物都没有。
#
# 这一点很重要，因为夹具中的注册记录是真实的。其中的分类预测集带有生产环境算出的 ``ic_mean_daily``，而生产环境只使用连续收益率计算该指标。因此，缺少这一列的产物与自身的注册记录相矛盾，``11_ml_pipeline/07_case_study_insights`` 会因此中止整个笔记本。若改为计算评分与二元标签的相关性，衡量的就是评分区分类别的能力，而非评分排序与已实现收益率排序的一致程度。
#
# 这些测试限定了该列取值的来源，这里很容易出现不易察觉的错误：值必须来自连续目标，绝不能来自类别列。
"""A seeded classification prediction set carries a continuous eval_actual.

The canonical registries hold one invariant that the CI fixture has to reproduce:
a prediction artifact carries ``eval_actual`` exactly when its training run's label
is declared in ``labels.classification_eval_label`` in that case study's
``setup.yaml``. Measured across all nine, of 5,290 linear artifacts, every artifact
of a declared label has the column and no other artifact does.

It matters because the registry rows in the fixture are real. A classification
prediction set in them carries the ``ic_mean_daily`` production computed, and
production only computes it against the continuous return. An artifact without the
column therefore contradicts its own registry row, and
``11_ml_pipeline/07_case_study_insights`` refuses the whole notebook over it rather
than correlate the score against the binary label, which measures class separation
rather than a ranking against realized returns.

These tests pin where the column's values may come from, which is the part that is
easy to get subtly wrong: a continuous target, never a class column.
"""

import sqlite3

import polars as pl
import pytest

from tests.fixtures import seed_results

# 这里使用两个案例，因为填充程序有两条执行路径。如果组内没有现成的产物，就基于构造的网格生成该组数据，下方的加密资产夹具就是这种情况。如果组内已有一个产物，就使用它提供的面板填充该组其余预测集。
REWRITTEN_CS = "crypto_perps_funding"
REWRITTEN_CLS_LABEL = "fwd_dir_8h"
CASE_STUDY = "sp500_equity_option_analytics"
CLASSIFICATION_LABEL = "fwd_dir_5d"
REGRESSION_LABEL = "fwd_ret_5d"


def _registry(cs_dir, rows):
    # 中文说明
    # 最小注册库，每行对应一次训练和一个预测集。
    """A minimal registry holding one training run and prediction set per row."""
    db = cs_dir / "run_log" / "registry.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE training_runs (training_hash TEXT, label TEXT, family TEXT)")
    con.execute(
        "CREATE TABLE prediction_sets (prediction_hash TEXT, training_hash TEXT, split TEXT)"
    )
    for p_hash, label in rows:
        con.execute("INSERT INTO training_runs VALUES (?, ?, 'linear')", (f"t_{p_hash}", label))
        con.execute(
            "INSERT INTO prediction_sets VALUES (?, ?, 'validation')", (p_hash, f"t_{p_hash}")
        )
    con.commit()
    con.close()


def _write_artifact(cs_dir, p_hash, frame):
    path = cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _read(cs_dir, p_hash):
    return pl.read_parquet(cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet")


def _panel(n_dates=8, n_symbols=4, *, actual, eval_actual=None):
    # 中文说明
    # 参考产物与真实产物结构相同，所用的键也与真实数据中的键相似。
    """A reference artifact shaped like a real one, on real-looking keys."""
    import datetime as dt

    dates = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n_dates)]
    rows = {
        "symbol": [f"S{j}" for _ in dates for j in range(n_symbols)],
        "timestamp": [d for d in dates for _ in range(n_symbols)],
        "fold": [i // 4 % 2 for i in range(n_dates) for _ in range(n_symbols)],
        "actual": actual * (n_dates * n_symbols // len(actual)),
        "prediction": [0.001 * i for i in range(n_dates * n_symbols)],
    }
    frame = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Date))
    if eval_actual is not None:
        frame = frame.with_columns(
            pl.Series("eval_actual", eval_actual * (n_dates * n_symbols // len(eval_actual)))
        )
    return frame


@pytest.fixture
def cs_dir(tmp_path):
    return tmp_path / CASE_STUDY


@pytest.fixture
def rewritten_cs_dir(tmp_path):
    return tmp_path / REWRITTEN_CS


def test_a_fabricated_classification_set_gets_a_continuous_eval_target(rewritten_cs_dir):
    _registry(rewritten_cs_dir, [("aaaa", REWRITTEN_CLS_LABEL)])
    seed_results._backfill_all_prediction_parquets(rewritten_cs_dir, REWRITTEN_CS)

    frame = _read(rewritten_cs_dir, "aaaa")
    assert "eval_actual" in frame.columns
    # 这里需要连续值，不能使用类别编码。评分与只有两个取值的列之间的秩相关性衡量的是评分区分类别的能力，类似于 AUC；IC 衡量的则是评分排序与已实现收益率排序的一致程度。
    assert frame["eval_actual"].n_unique() > 2


def test_a_reference_artifacts_own_eval_target_survives_seeding(cs_dir):
    # 'keeper' 是填充程序原样保留的真实产物；同一 (split, label) 组中的其他预测集都基于它提供的面板填充。
    _registry(cs_dir, [("keeper", CLASSIFICATION_LABEL), ("seeded", CLASSIFICATION_LABEL)])
    _write_artifact(
        cs_dir,
        "keeper",
        _panel(actual=[0.0, 1.0, 1.0, 0.0], eval_actual=[-0.02, 0.03, 0.01, -0.04]),
    )
    seed_results._backfill_all_prediction_parquets(cs_dir, CASE_STUDY)

    seeded = _read(cs_dir, "seeded")
    reference = _read(cs_dir, "keeper")
    assert "eval_actual" in seeded.columns
    # 按键逐行比较，不能只检查集合包含关系：无论是打乱顺序的列，还是只取一个常数的列，只要其值取自
    # from the same values would pass containment while pairing every score with the
    # 错误的已实现收益率配对，而这正是本测试要发现的错误。
    joined = seeded.join(
        reference.select("symbol", "timestamp", "eval_actual"),
        on=["symbol", "timestamp"],
        how="inner",
        suffix="_reference",
    )
    assert joined.height == seeded.height
    assert joined["eval_actual"].to_list() == joined["eval_actual_reference"].to_list()


def test_a_class_valued_actual_is_never_reused_as_the_eval_target(cs_dir):
    # 参考产物是分类产物，自身没有 eval_actual，因此它的 `actual` 是类别标签。若将这一列直接用作评估目标，二元目标就会占据本应存放连续收益率的位置。
    _registry(cs_dir, [("keeper", CLASSIFICATION_LABEL), ("seeded", CLASSIFICATION_LABEL)])
    _write_artifact(cs_dir, "keeper", _panel(actual=[0.0, 1.0, 1.0, 0.0]))
    seed_results._backfill_all_prediction_parquets(cs_dir, CASE_STUDY)

    seeded = _read(cs_dir, "seeded")
    assert "eval_actual" in seeded.columns
    assert set(seeded["eval_actual"].to_list()) != {0.0, 1.0}
    assert seeded["eval_actual"].n_unique() > 2


def test_every_set_of_one_group_agrees_on_the_realized_return(rewritten_cs_dir):
    _registry(
        rewritten_cs_dir,
        [("one", REWRITTEN_CLS_LABEL), ("two", REWRITTEN_CLS_LABEL)],
    )
    seed_results._backfill_all_prediction_parquets(rewritten_cs_dir, REWRITTEN_CS)

    one, two = _read(rewritten_cs_dir, "one"), _read(rewritten_cs_dir, "two")
    joined = one.join(two, on=["symbol", "timestamp"], how="inner", suffix="_two")
    assert joined.height == one.height
    assert joined["eval_actual"].to_list() == joined["eval_actual_two"].to_list()


def test_a_regression_set_carries_no_eval_target(cs_dir):
    # 生产环境从不为回归标签写入这一列，即使填充预测集所用的面板是一个含有该列的分类产物。
    _registry(cs_dir, [("keeper", REGRESSION_LABEL), ("seeded", REGRESSION_LABEL)])
    _write_artifact(
        cs_dir,
        "keeper",
        _panel(actual=[-0.01, 0.02, 0.03, -0.02], eval_actual=[-0.02, 0.03, 0.01, -0.04]),
    )
    seed_results._backfill_all_prediction_parquets(cs_dir, CASE_STUDY)

    assert "eval_actual" not in _read(cs_dir, "seeded").columns
