# 中文说明
# 测试 tests/create_test_data.py 中用于生成 CI 测试数据的子采样器。
#
# 生产数据的模式发生变化时，只有子采样器能防止 CI 测试数据在无人察觉的情况下继续沿用旧模式。
# 因此，这里的断言针对的是那些一旦失守、直到 CI 作业失败才会暴露的条件：
# 缩减数据后仍保留标准模式，保留原有的公司标识，
# 不按日期重新推导标识，
# 并且清单如实记录实际写入的内容。
"""Tests for the CI fixture subsampler in tests/create_test_data.py.

The subsampler is the only thing standing between a schema change in production
data and a CI fixture set that silently predates it, so the properties asserted
here are the ones whose violation is invisible until a job goes red: that the
canonical schema survives the reduction, that firm identity is preserved rather
than re-derived per date, and that the manifest describes what was written.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tests.create_test_data import (
    _13F_REQUIRED_COLUMNS,
    FIRM_CHAR_SPLITS,
    Dataset,
    _firm_char_tensor_dir,
    _load_13f_producer,
    build_firm_characteristics,
    build_institutional_holdings_13f,
    roots_overlap,
    write_manifest,
)

# 以下是 data/equities/positioning/13f_download.py 写入的列，直接抄自其
# select() 和 agg() 调用，并非从 create_test_data 导入。如果从
# _13F_REQUIRED_COLUMNS 读取这些列，下面的每个测试都会认同该常量列出的内容，
# 即使它漏列了某些列。
_PRODUCER_13F_SCHEMAS: dict[str, tuple[str, ...]] = {
    "institutional_holdings.parquet": (
        "cik",
        "accession_no",
        "issuer",
        "cusip",
        "value_thousands",
        "shares",
        "put_call",
        "report_date",
        "filing_date",
        "company_name",
    ),
    "institution_stock_edges.parquet": (
        "institution_id",
        "stock_id",
        "institution_name",
        "stock_name",
        "weight_value",
        "weight_shares",
        "report_date",
        "timestamp",
    ),
    "stock_features.parquet": (
        "cusip",
        "issuer_name",
        "n_inst_holders",
        "total_inst_value_usd",
        "avg_position_size_usd",
        "position_size_std_usd",
        "timestamp",
        "ownership_hhi",
        "inst_coverage_pct",
        "position_cv",
        "inst_value_change_usd",
        "inst_pct_change",
    ),
}


def ctd_13f_required_columns() -> dict[str, tuple[str, ...]]:
    # 中文说明
    # 标准 13F 模式，使测试数据框可依据同一来源构建。
    """The canonical 13F schemas, so a test frame is built from one source."""
    return _PRODUCER_13F_SCHEMAS


def test_13f_required_columns_cover_the_producer_schemas() -> None:
    # 中文说明
    # 如果生成程序输出的某列未纳入检查，问题要到运行 ch22 时才会暴露。
    #
    # 22_rag/07 重新构建 ``stock_features``，并使用 ``assert_frame_equal`` 进行比较，
    # 该比较会检查整个模式。因此，对于旧版生成程序生成的源文件，
    # 只要缺少任何一列就必须拒绝，检查范围不能局限于
    # 加载器按名称读取的那几列。
    """A column the producer emits but the check omits is invisible until ch22 runs.

    22_rag/07 rebuilds ``stock_features`` and compares it with ``assert_frame_equal``,
    which checks the whole schema. A source artifact from an older producer
    generation therefore has to be rejected on any missing column, not only on the
    few a loader reads by name.
    """
    assert {name: set(columns) for name, columns in _13F_REQUIRED_COLUMNS.items()} == {
        name: set(columns) for name, columns in _PRODUCER_13F_SCHEMAS.items()
    }


def _write_tensor(path: Path, dates: list[int], n_firms: int, seed: int) -> None:
    # 中文说明
    # 按发布时的 (date, firm, variable) 布局写入一个 Char_*.npz 文件。
    #
    # -99.99 是归档文件中的缺失值标记。转换器会丢弃这些单元格，
    # 各家公司的观测次数因此不同。
    """Write a Char_*.npz in the published (date, firm, variable) layout.

    -99.99 is the archive's missing marker; the converter drops those cells,
    which is what makes firm observation counts differ.
    """
    rng = np.random.default_rng(seed)
    variables = ["ret", "BEME", "AT"]
    data = rng.normal(size=(len(dates), n_firms, len(variables)))
    # 公司 f 在前 f 个日期均无观测，因此覆盖率随公司索引增大而严格递减，
    # 哪些公司“观测次数最多”也就有了确定的答案。
    for firm in range(n_firms):
        data[:firm, firm, 0] = -99.99
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        date=np.asarray(dates),
        variable=np.asarray(variables),
        data=data,
    )


@pytest.fixture
def source(tmp_path: Path) -> Path:
    # 中文说明
    # 包含三个特征张量的最小生产数据根目录。
    """A minimal production data root carrying the three characteristic tensors."""
    char_dir = tmp_path / "equities" / "firm_characteristics" / "dl_asset_pricing" / "char"
    _write_tensor(char_dir / "Char_train.npz", [19670131, 19670228, 19670331], 6, seed=0)
    _write_tensor(char_dir / "Char_valid.npz", [19870130, 19870227], 5, seed=1)
    _write_tensor(char_dir / "Char_test.npz", [19920131, 19920228], 5, seed=2)
    return tmp_path


def test_tensor_dir_accepts_the_manually_unzipped_layout(tmp_path: Path) -> None:
    # 中文说明
    # 手动解压会保留 datasets/char/ 路径，而 download.py 的解压程序会去掉这段路径。
    """A manual unzip leaves datasets/char/; download.py's extractor strips it."""
    nested = (
        tmp_path / "equities" / "firm_characteristics" / "dl_asset_pricing" / "datasets" / "char"
    )
    for _, filename, _ in FIRM_CHAR_SPLITS:
        _write_tensor(nested / filename, [19670131], 2, seed=3)
    assert _firm_char_tensor_dir(tmp_path) == nested


def test_tensor_dir_reports_where_it_looked(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="datasets/char/"):
        _firm_char_tensor_dir(tmp_path)


def test_fixture_carries_the_canonical_schema(source: Path, tmp_path: Path) -> None:
    # 中文说明
    # symbol/timestamp/split 中缺少任何一列，加载器都会拒绝该数据。正是这项检查
    # 导致 ch04、ch11-12 和 cs-us_firm_characteristics 的作业失败。
    """The loader rejects anything lacking symbol/timestamp/split - the exact gate
    that took ch04, ch11-12 and cs-us_firm_characteristics red."""
    output = tmp_path / "out"
    build_firm_characteristics(source, output)

    for split in ("all", "train", "valid", "test"):
        path = (
            output / "equities" / "firm_characteristics" / f"firm_characteristics_{split}.parquet"
        )
        assert path.exists(), f"{split} fixture missing"
        frame = pl.read_parquet(path)
        assert {"symbol", "timestamp", "split"}.issubset(frame.columns)
        assert frame["timestamp"].dtype == pl.Date
        assert frame["symbol"].dtype == pl.UInt32
        # 旧列名不得再次出现，与标准列名并存。
        assert "date" not in frame.columns


def test_all_is_the_concatenation_of_the_splits(source: Path, tmp_path: Path) -> None:
    output = tmp_path / "out"
    build_firm_characteristics(source, output)
    out_dir = output / "equities" / "firm_characteristics"

    all_frame = pl.read_parquet(out_dir / "firm_characteristics_all.parquet")
    parts = sum(
        len(pl.read_parquet(out_dir / f"firm_characteristics_{split}.parquet"))
        for split, _, _ in FIRM_CHAR_SPLITS
    )
    assert len(all_frame) == parts
    assert set(all_frame["split"].unique()) == {"train", "valid", "test"}


def test_symbol_namespaces_stay_disjoint_across_splits(source: Path, tmp_path: Path) -> None:
    # 中文说明
    # 归档数据未提供不同数据划分之间的公司映射，因此，若同一证券代码出现在两个划分中，
    # 就等于断言二者代表同一家公司，而数据并不支持这一判断。
    """The archive publishes no cross-split firm mapping, so a symbol that appears
    in two splits would assert an identity the data does not support."""
    output = tmp_path / "out"
    build_firm_characteristics(source, output)
    all_frame = pl.read_parquet(
        output / "equities" / "firm_characteristics" / "firm_characteristics_all.parquet"
    )

    per_split = {
        split: set(all_frame.filter(pl.col("split") == split)["symbol"].to_list())
        for split in ("train", "valid", "test")
    }
    assert not per_split["train"] & per_split["valid"]
    assert not per_split["train"] & per_split["test"]
    assert not per_split["valid"] & per_split["test"]


def test_subsampling_keeps_whole_firm_histories(source: Path, tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 保留观测次数最多的 N 家公司时，必须保留其完整的时间序列。
    #
    # 如果改为按日期分别子采样，每家入选公司的时间序列都会出现缺口，
    # 后续的每个滞后项、交叉验证折和横截面排名，都将基于
    # 一个构成逐月变化的横截面计算。
    """Keeping the N most-observed firms must not truncate their time series.

    Subsampling per date instead would leave each retained firm with holes, and
    every downstream lag, fold and cross-sectional rank would then be computed
    over a cross-section that changes shape month to month.
    """
    monkeypatch.setattr("tests.create_test_data.FIRM_CHAR_MAX_ENTITIES", 2)
    output = tmp_path / "out"
    build_firm_characteristics(source, output)

    train = pl.read_parquet(
        output / "equities" / "firm_characteristics" / "firm_characteristics_train.parquet"
    )
    assert train["symbol"].n_unique() == 2
    # 按测试数据的构造，公司 0 和 1 的观测次数最多（分别有 3 个和 2 个观测日期）。
    per_firm = train.group_by("symbol").len().sort("symbol")
    assert per_firm["len"].to_list() == [3, 2]


def test_subsampling_is_deterministic(source: Path, tmp_path: Path) -> None:
    # 中文说明
    # 观测次数相同时按证券代码排序，因此重新生成的测试数据可以逐字节比较。
    """Ties are broken by symbol, so a regenerated fixture is byte-comparable."""
    first = tmp_path / "a"
    second = tmp_path / "b"
    build_firm_characteristics(source, first)
    build_firm_characteristics(source, second)

    for split in ("all", "train", "valid", "test"):
        rel = Path("equities") / "firm_characteristics" / f"firm_characteristics_{split}.parquet"
        assert pl.read_parquet(first / rel).equals(pl.read_parquet(second / rel))


def test_manifest_records_sizes_and_preserves_unselected_entries(tmp_path: Path) -> None:
    # 中文说明
    # 使用 --dataset 只处理一个数据集时，不得清空清单的其余部分。
    """A single --dataset run must not blank the rest of the manifest."""
    output = tmp_path / "out"
    output.mkdir()
    (output / "manifest.json").write_text(
        '{"version": "1", "subsets": {"etfs": {"max_symbols": 15}}, '
        '"files": {"etfs/etf_universe.parquet": {"size_bytes": 1, "size_mb": 0.0}}}'
    )
    target = output / "equities" / "firm_characteristics"
    target.mkdir(parents=True)
    written = target / "firm_characteristics_all.parquet"
    pl.DataFrame({"symbol": [1]}).write_parquet(written)

    dataset = Dataset(
        name="firm_characteristics",
        description="test",
        build=lambda source, output: [],
        owns=(Path("equities") / "firm_characteristics",),
        budget={"max_entities": 200},
    )
    import tests.create_test_data as ctd

    monkeypatched = dict(ctd.DATASETS_BY_NAME, firm_characteristics=dataset)
    original = ctd.DATASETS_BY_NAME
    ctd.DATASETS_BY_NAME = monkeypatched
    try:
        manifest_path = write_manifest(output, {"firm_characteristics": [written]})
    finally:
        ctd.DATASETS_BY_NAME = original

    manifest = json.loads(manifest_path.read_text())
    assert manifest["subsets"]["etfs"] == {"max_symbols": 15}, "unselected subset was dropped"
    assert manifest["files"]["etfs/etf_universe.parquet"]["size_bytes"] == 1
    entry = manifest["files"]["equities/firm_characteristics/firm_characteristics_all.parquet"]
    assert entry["size_bytes"] == written.stat().st_size
    assert manifest["subsets"]["firm_characteristics"]["max_entities"] == 200


def test_manifest_drops_entries_the_rebuild_no_longer_produces(tmp_path: Path) -> None:
    # 中文说明
    # 已经改名或不再生成的文件不得一直留在清单中。
    """A renamed or discontinued artifact must not stay listed forever."""
    output = tmp_path / "out"
    target = output / "equities" / "firm_characteristics"
    target.mkdir(parents=True)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "version": "1",
                "subsets": {},
                "files": {
                    # 位于数据集的 owns 路径下，但本次运行未生成该文件。
                    "equities/firm_characteristics/firm_characteristics_46.parquet": {
                        "size_bytes": 9,
                        "size_mb": 0.0,
                    },
                    # 位于该路径之外，属于另一个数据集，必须保留。
                    "equities/positioning/13f/stock_features.parquet": {
                        "size_bytes": 7,
                        "size_mb": 0.0,
                    },
                },
            }
        )
    )
    written = target / "firm_characteristics_all.parquet"
    pl.DataFrame({"symbol": [1]}).write_parquet(written)

    dataset = Dataset(
        name="firm_characteristics",
        description="test",
        build=lambda source, output: [],
        owns=(Path("equities") / "firm_characteristics",),
    )
    import tests.create_test_data as ctd

    original = ctd.DATASETS_BY_NAME
    ctd.DATASETS_BY_NAME = dict(original, firm_characteristics=dataset)
    try:
        manifest_path = write_manifest(output, {"firm_characteristics": [written]})
    finally:
        ctd.DATASETS_BY_NAME = original

    files = json.loads(manifest_path.read_text())["files"]
    assert "equities/firm_characteristics/firm_characteristics_46.parquet" not in files
    assert "equities/firm_characteristics/firm_characteristics_all.parquet" in files
    assert files["equities/positioning/13f/stock_features.parquet"]["size_bytes"] == 7


def test_13f_builder_rejects_a_stale_derived_artifact(tmp_path: Path) -> None:
    # 中文说明
    # 只验证持仓数据，会让过时的边文件或特征文件通过检查。
    #
    # 读者实际遇到的就是 ``stock_features``：旧版生成程序将发行人列命名为
    # ``issuer``，而 10_text_feature_engineering/02 读取的列是
    # ``issuer_name``。
    """Validating the holdings alone lets a stale edges or features file through.

    ``stock_features`` is the case that reached readers: an older producer spelled
    its issuer column ``issuer``, and 10_text_feature_engineering/02 reads
    ``issuer_name``.
    """
    source = tmp_path / "source"
    holdings_dir = source / "equities" / "positioning" / "13f"
    holdings_dir.mkdir(parents=True)

    for filename, columns in ctd_13f_required_columns().items():
        frame = pl.DataFrame({column: [0] for column in columns})
        if filename == "stock_features.parquet":
            frame = frame.drop("issuer_name").with_columns(pl.lit("ACME").alias("issuer"))
        frame.write_parquet(holdings_dir / filename)

    with pytest.raises(ValueError, match=r"stock_features\.parquet.*\['issuer_name'\]"):
        build_institutional_holdings_13f(source, tmp_path / "out")


def test_13f_builder_rejects_a_source_missing_a_derived_feature(tmp_path: Path) -> None:
    # 中文说明
    # 没有下游程序按名称加载 ``ownership_hhi``，但 ch22 的一致性检查仍需要这一列。
    """No consumer loads ``ownership_hhi`` by name, and ch22's parity check still needs it."""
    source = tmp_path / "source"
    holdings_dir = source / "equities" / "positioning" / "13f"
    holdings_dir.mkdir(parents=True)

    for filename, columns in ctd_13f_required_columns().items():
        frame = pl.DataFrame({column: [0] for column in columns})
        if filename == "stock_features.parquet":
            frame = frame.drop("ownership_hhi")
        frame.write_parquet(holdings_dir / filename)

    with pytest.raises(ValueError, match=r"stock_features\.parquet.*\['ownership_hhi'\]"):
        build_institutional_holdings_13f(source, tmp_path / "out")


def _write_13f_source(holdings_dir: Path, drop_cik: str | None = None) -> pl.DataFrame:
    # 中文说明
    # 写入一套由三个文件组成、彼此一致的 13F 源数据，并返回持仓数据。
    #
    # 生成程序要求的每家机构都申报了三个发行人在 2023 年之后两个季度的持仓：
    # 用其中一个季度构建图，以前一个季度为基准衡量持股变化。
    # 派生文件由生成程序本身生成，
    # 因此源数据在构造时就保持一致。测试有意改动这套数据时，
    # 检验的就是检查逻辑本身，而非测试数据。
    #
    # ``drop_cik`` 会从全部三个文件中略去同一家机构。如果只依据持仓数据中
    # 已有的 CIK 重建，就无法发现这种缺失。
    """Write a consistent three-artifact 13F source and return the holdings.

    Every institution the producer requests, filing two post-2023 quarters for
    three issuers: one quarter to build the graph from and a prior one to measure
    ownership change against. The derived artifacts come from the producer itself,
    so the source is consistent by construction and a test that perturbs it is
    testing the check rather than the fixture.

    ``drop_cik`` omits one institution from all three artifacts, which is the case
    a rebuild keyed on the holdings' own CIKs cannot see.
    """
    producer = _load_13f_producer()
    ciks = [cik for _, cik in producer.INSTITUTIONS if cik != drop_cik]
    rows = []
    for report_date, filing_date in (
        (date(2024, 6, 30), date(2024, 8, 14)),
        (date(2024, 9, 30), date(2024, 11, 14)),
    ):
        for cik in ciks:
            for index, (cusip, issuer) in enumerate(
                (("037833100", "APPLE INC"), ("594918104", "MICROSOFT"), ("67066G104", "NVIDIA"))
            ):
                rows.append(
                    {
                        "cik": cik,
                        "accession_no": f"{cik}-{report_date:%Y%m%d}-{index}",
                        "issuer": issuer,
                        "cusip": cusip,
                        "value_thousands": 1_000_000 * (index + 1) + int(cik[-4:]),
                        "shares": 10_000 * (index + 1),
                        "put_call": "",
                        "report_date": report_date,
                        "filing_date": filing_date,
                        "company_name": f"INSTITUTION {cik}",
                    }
                )
    holdings = pl.DataFrame(rows)
    holdings.write_parquet(holdings_dir / "institutional_holdings.parquet")

    features, edges, *_ = producer.build_features_and_matrix(holdings, expected_ciks=ciks)
    edges.write_parquet(holdings_dir / "institution_stock_edges.parquet")
    features.write_parquet(holdings_dir / "stock_features.parquet")
    return holdings


def test_13f_builder_rejects_a_source_missing_a_requested_institution(tmp_path: Path) -> None:
    # 中文说明
    # 一组文件即使彼此一致，也可能漏掉一家机构。
    #
    # 22_rag/07 按 CIK 请求全部十家机构。如果持仓文件恰好缺少其中一家，
    # 图会把这个覆盖缺口解读为该投资管理机构缺席，而不会识别出测试数据有误。
    # 如果只依据持仓数据中已有的 CIK 重建，所得结果就会与自身一致，
    # 从而通过检查。
    """A consistent artifact set can still be short one institution.

    22_rag/07 asks for all ten by CIK, so a holdings file that simply lacks one is
    a coverage gap the graph reads as an absent manager rather than as a broken
    fixture. Keyed on the holdings' own CIKs the rebuild would agree with itself
    and pass.
    """
    source = tmp_path / "source"
    holdings_dir = source / "equities" / "positioning" / "13f"
    holdings_dir.mkdir(parents=True)
    missing = _load_13f_producer().INSTITUTIONS[0][1]
    _write_13f_source(holdings_dir, drop_cik=missing)

    with pytest.raises(ValueError, match=rf"cover none of the filings of \['{missing}'\]"):
        build_institutional_holdings_13f(source, tmp_path / "out")


def test_13f_builder_rejects_derived_artifacts_the_holdings_do_not_produce(tmp_path: Path) -> None:
    # 中文说明
    # 列齐全并不意味着文件与当前生成程序的输出一致。
    #
    # 22_rag/07 会重建边和特征，并比较整个数据框。因此，如果源数据的派生文件中
    # 存有过时的值，它在这里仍能通过所有列名检查，
    # 直到运行笔记本时才会失败。
    """A complete column set is not the same artifact as the current producer's.

    22_rag/07 rebuilds edges and features and compares whole frames, so a source
    whose derived files carry stale values passes every name check here and fails
    the notebook instead.
    """
    source = tmp_path / "source"
    holdings_dir = source / "equities" / "positioning" / "13f"
    holdings_dir.mkdir(parents=True)
    _write_13f_source(holdings_dir)

    features_path = holdings_dir / "stock_features.parquet"
    pl.read_parquet(features_path).with_columns(
        pl.col("total_inst_value_usd") * 1000
    ).write_parquet(features_path)

    with pytest.raises(ValueError, match=r"stock_features\.parquet is not what the current"):
        build_institutional_holdings_13f(source, tmp_path / "out")


def test_overlapping_roots_are_rejected(tmp_path: Path) -> None:
    # 中文说明
    # 如果输入和输出共用一个根目录，使用 --clean 会删除随后要读取的生产数据。
    """--clean plus one root would delete the production data it then reads."""
    root = tmp_path / "data"
    nested = root / "fixtures"
    assert roots_overlap(root, root) is not None
    assert roots_overlap(root, nested) is not None
    assert roots_overlap(nested, root) is not None
    assert roots_overlap(root, tmp_path / "elsewhere") is None


def test_13f_builder_copies_a_complete_artifact_set(tmp_path: Path) -> None:
    source = tmp_path / "source"
    holdings_dir = source / "equities" / "positioning" / "13f"
    holdings_dir.mkdir(parents=True)
    _write_13f_source(holdings_dir)

    output = tmp_path / "out"
    written = build_institutional_holdings_13f(source, output)

    assert {path.name for path in written} == set(ctd_13f_required_columns())
    assert all(path.exists() for path in written)
    for path in written:
        assert set(ctd_13f_required_columns()[path.name]).issubset(pl.read_parquet(path).columns)
