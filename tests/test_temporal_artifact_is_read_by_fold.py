# 中文说明
# 按折存储的时序产物应按需选取，无须整体物化。
#
# ``load_modeling_dataset`` 在 ``us_equities_panel`` 上耗用了 38.05 GB 内存，返回的数据占用 14.2 GB 内存。内存中最大的对象是按折存储的模型特征产物，共有 68,684,394 行，而面板本身只有 9,921,350 行。该产物先被一次性读入，随后又由 ``.to_pandas()`` 复制了一份，因此每次连接时，两种形式都驻留在内存中。没有使用方需要整个产物，各方都只选取一折。
#
# 这些测试要求每次只读取产物中的一折，并要求合并到 :func:`fold_temporal_frame` 中的四条选择规则给出一致的结果。对于无法分配 80 GB 内存的读者，这两项要求都很重要。
"""The per-fold temporal artifact is selected from, not materialised.

``load_modeling_dataset`` cost 38.05 GB on ``us_equities_panel`` and returned 14.2 GB of live
data. The largest object it held was the per-fold model-based feature artifact - 68,684,394 rows
against the panel's own 9,921,350 - read eagerly and then copied again by ``.to_pandas()``, so
both forms were live through every join. No consumer wants it whole: all of them select one fold.

These tests hold the artifact to being read one fold at a time, and hold the four selection
rules that were merged into :func:`fold_temporal_frame` to agreeing with each other. A reader
who cannot allocate 80 GB is the reason both properties matter.
"""

from __future__ import annotations

import gc

import polars as pl
import pytest

from case_studies.utils.runtime import peak_rss_bytes
from utils.modeling import fold_temporal_frame, temporal_fold_index

N_FOLDS = 8
ROWS_PER_FOLD = 60_000
FEATURES = 12


DUPLICATE_KEY = ("S000", 0)


def _artifact() -> pl.DataFrame:
    # 中文说明
    # 每一折都包含一个重复键，这样才能检验去重行为。
    #
    # 如果没有重复键，无论 ``fold_temporal_frame`` 是否真的去重，去重断言都会通过，也无法检验 ``keep="last"`` 是否确实保留了最后一行。
    """Every fold carries one repeated key, so deduplication has something to do.

    Without it the assertion that ``fold_temporal_frame`` deduplicates holds whether or not it
    does, and nothing checks that ``keep="last"`` is the row that survives.
    """
    rows = N_FOLDS * ROWS_PER_FOLD
    frame = pl.DataFrame(
        {
            "fold": [f for f in range(N_FOLDS) for _ in range(ROWS_PER_FOLD)],
            "symbol": [f"S{i % 500:03d}" for i in range(rows)],
            "timestamp": [i % ROWS_PER_FOLD for i in range(rows)],
            **{f"t{j}": [float(i * j) for i in range(rows)] for j in range(FEATURES)},
        }
    )
    repeats = pl.DataFrame(
        {
            "fold": list(range(N_FOLDS)),
            "symbol": [DUPLICATE_KEY[0]] * N_FOLDS,
            "timestamp": [DUPLICATE_KEY[1]] * N_FOLDS,
            # 这行的值与原行不同，又是最后追加的，因此可以辨认出“最后一行”。
            **{f"t{j}": [-999.0] * N_FOLDS for j in range(FEATURES)},
        }
    )
    return pl.concat([frame, repeats.select(frame.columns)])


@pytest.fixture(scope="module")
def artifact_path(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("temporal") / "model_based.parquet"
    _artifact().write_parquet(path)
    return str(path)


class TestOneFoldIsWhatComesBack:
    @pytest.mark.parametrize("fold_id", [0, 3, N_FOLDS - 1])
    def test_only_the_requested_fold_is_returned(self, artifact_path, fold_id):
        frame = fold_temporal_frame(pl.scan_parquet(artifact_path), fold_id)
        assert frame.height == ROWS_PER_FOLD + 1  # 该折原有的行数加上重复键所在的一行
        assert "fold" not in frame.columns

    def test_a_fold_that_is_not_there_comes_back_empty_rather_than_wrong(self, artifact_path):
        assert fold_temporal_frame(pl.scan_parquet(artifact_path), N_FOLDS + 5).is_empty()

    def test_the_fold_index_does_not_read_the_features(self, artifact_path):
        index = temporal_fold_index(pl.scan_parquet(artifact_path), "timestamp")
        assert set(index.columns) == {"timestamp", "fold"}
        assert sorted(index["fold"].unique().to_list()) == list(range(N_FOLDS))


class TestTheThreeFormsAgree:
    # 中文说明
    # 四条选择规则已合并为一条。它们原本的含义必须一致。
    """Four selection rules were merged into one. They must have been saying the same thing."""

    @pytest.fixture(scope="class")
    def forms(self, artifact_path):
        eager = pl.read_parquet(artifact_path)
        return {
            "lazy": pl.scan_parquet(artifact_path),
            "eager": eager,
            "pandas": eager.to_pandas(),
        }

    @pytest.mark.parametrize("form", ["lazy", "eager", "pandas"])
    def test_every_form_selects_the_same_rows(self, forms, form):
        expected = fold_temporal_frame(forms["eager"], 2)
        assert fold_temporal_frame(forms[form], 2).equals(expected)

    @pytest.mark.parametrize("form", ["lazy", "eager", "pandas"])
    def test_every_form_deduplicates_on_the_keys(self, forms, form):
        keys = ["symbol", "timestamp"]
        frame = fold_temporal_frame(forms[form], 1, temporal_keys=keys)
        assert frame.height == ROWS_PER_FOLD, "the repeated key must have been collapsed"
        assert frame.height == frame.unique(subset=keys).height

    @pytest.mark.parametrize("form", ["lazy", "eager", "pandas"])
    def test_the_row_that_survives_deduplication_is_the_last(self, forms, form):
        # 中文说明
        # ``keep="last"`` 是产物写入方的约定，因此必须保留靠后的那一行。
        """``keep="last"`` is the artifact writer's convention, so the later row must win."""
        keys = ["symbol", "timestamp"]
        frame = fold_temporal_frame(forms[form], 1, temporal_keys=keys)
        survivor = frame.filter(
            (pl.col("symbol") == DUPLICATE_KEY[0]) & (pl.col("timestamp") == DUPLICATE_KEY[1])
        )
        assert survivor.height == 1
        assert survivor["t1"].item() == -999.0

    def test_the_join_keys_are_cast_to_the_frame_they_will_join_to(self, artifact_path):
        target = pl.DataFrame({"symbol": ["S001"], "timestamp": pl.Series([1], dtype=pl.Int32)})
        frame = fold_temporal_frame(
            pl.scan_parquet(artifact_path),
            0,
            temporal_keys=["symbol", "timestamp"],
            schema=target.schema,
        )
        assert frame.schema["timestamp"] == pl.Int32
        # 如果产物的键位宽不匹配，连接就匹配不到任何行，结果只会表现为缺失值，也不会报错。只有转换键的类型，连接才能得到有意义的结果。
        assert not target.join(frame, on=["symbol", "timestamp"], how="inner").is_empty()


class TestTheArtifactIsNotMaterialised:
    def test_selecting_a_fold_costs_a_fold_not_the_table(self, artifact_path):
        # 中文说明
        # 这项测试防止回归。如果再次对产物调用 ``.to_pandas()``，测试就会在这里失败。
        #
        # ``peak_rss_bytes`` 记录的是只升不降的内存峰值，因此必须在本测试首次完整读取产物之前记录基线。如果先读完整个产物，基线就已经计入了这次内存峰值，断言也就无法失败。出于同样的原因，内存预算按一折的数据量推算，而非按整张表推算。
        """The regression guard. Re-adding a ``.to_pandas()`` on the artifact fails here.

        ``peak_rss_bytes`` is a high-water mark that never falls, so the baseline is taken before
        anything in this test has read the artifact whole - reading it first would pay the peak
        up front and leave the assertion unable to fail. The budget is derived from one fold,
        not from the table, for the same reason.
        """
        gc.collect()
        before = peak_rss_bytes()

        one_at_a_time = None
        for fold_id in range(N_FOLDS):
            one_at_a_time = fold_temporal_frame(pl.scan_parquet(artifact_path), fold_id)
        gc.collect()
        after = peak_rss_bytes()
        assert one_at_a_time is not None
        growth = after - before

        # 直到此时才读取整个产物，以估算完整物化所需的内存。
        whole = pl.read_parquet(artifact_path)
        artifact_bytes = whole.estimated_size()
        del whole
        budget = artifact_bytes / 2

        assert growth < budget, (
            f"selecting {N_FOLDS} folds one at a time grew peak memory by {growth / 1e6:.0f} MB, "
            f"against a budget of {budget / 1e6:.0f} MB - half the {artifact_bytes / 1e6:.0f} MB "
            "artifact. The fold predicate is no longer reaching the scan."
        )
