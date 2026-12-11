#!/usr/bin/env python3
# 中文说明
# 对生产数据进行子采样，生成 ml4t/third-edition-test-data 中的 CI 测试数据集。
#
# 这是两步再生成流程的第 1 步。第 2 步由
# ``tests/generate_intermediates.py`` 执行，它以本脚本的输出为输入，运行各案例研究的流水线。
# ``tests/generate_test_data.sh`` 依次执行这两步。
#
# 每个数据集只在 DATASETS 中声明一次。声明指定其在
# ``--source`` 下的来源、在 ``--output`` 下的目标位置，以及缩减方式。
# 子采样规模记录在 test-data 仓库的 ``data/manifest.json`` 中。
# 每次运行都会根据 DATASETS 重写清单，确保清单与
# 实际生成的数据一致。
#
# ``tests/test_fixture_manifest_matches_builders.py`` 将清单中的每个条目
# 与相应声明及磁盘上的数据核对。它无法检查任何声明都未提及的文件。
# 这样的测试数据没有构建器，没有记录采样规模，也没有检查它与
# 需要关联的数据集是否匹配。正因如此，FNSPID 测试新闻的日期曾经全部晚于
# 配套价格面板的截止日期；一个期权面板所用的标的池与加载器文档所述不同，
# CI 却整整一年都显示通过。
# ``tests/test_every_fixture_file_has_a_producer.py`` 中的 ``UNPRODUCED``
# 列出了尚未处理的遗留项，
# 这份列表只会缩短。
#
# 本脚本也不会从空目录重建测试数据仓库。它在 ml4t/third-edition-test-data
# 的现有检出副本上运行，替换指定的数据集。
#
# ``--reconcile-manifest`` 根据这些声明和已有文件重写清单，不构建任何数据。
# 如果只改了声明而没有重新生成数据，就使用该选项；
# 如果数据也需要变动，就实际重新生成。
#
# 用法：
#     # 在现有的 test-data 检出副本上构建下方声明的所有数据集
#     uv run python tests/create_test_data.py         --source ~/Dropbox/ml4t/data --output ~/ml4t/test-data/data
#
#     # 只构建一个数据集；数据结构检查未通过时通常这样做
#     uv run python tests/create_test_data.py         --source ~/Dropbox/ml4t/data --output ~/ml4t/test-data/data         --dataset firm_characteristics
#
#     # 显示将写入的内容，不改动任何文件
#     uv run python tests/create_test_data.py --source ... --output ... --dry-run
#
# 切勿在这里或任何封装脚本中设置 PLOTLY_RENDERER=json。使用 JSON 渲染器执行的
# 笔记本不会输出 image/png，生成的图也就无法在 GitHub 上显示。
# 本脚本不写入笔记本，但以前的 shell 封装脚本会写入，
# 这个遗留问题由此产生。
"""Subsample production data into the CI fixture set in ml4t/third-edition-test-data.

This is step 1 of the two-step regeneration path; step 2 is
``tests/generate_intermediates.py``, which runs the case-study pipelines against
whatever this script produces. ``tests/generate_test_data.sh`` chains both.

Each dataset is declared once, in DATASETS, as a spec that names its source under
``--source``, its destination under ``--output``, and how it is reduced. The
subsample budgets are the ones recorded in ``data/manifest.json`` in the test-data
repo, which is rewritten from DATASETS on every run so the manifest cannot drift
from what was actually generated.

``tests/test_fixture_manifest_matches_builders.py`` checks each entry of the
manifest against a declaration and against the data on disk. What it cannot check
is a file no declaration mentions. A fixture in that state has no builder, no
recorded budget and nothing comparing it to the datasets it has to join against -
which is how the FNSPID news fixture came to sit entirely past the end of its own
price panel, and how an options panel built from a different universe than its
loader documents survived a year of green CI. ``UNPRODUCED`` in
``tests/test_every_fixture_file_has_a_producer.py`` is what is left of that backlog,
and it only shrinks.

It is also not a from-empty rebuild of the fixture repo: it operates on a checkout
of ml4t/third-edition-test-data and replaces the datasets it is asked for.

``--reconcile-manifest`` rewrites the manifest from those declarations and the
files that are there, building nothing. Use it when a declaration moves without
a regeneration; use a real regeneration when the data has to move.

Usage:
    # Every dataset declared below, over an existing test-data checkout
    uv run python tests/create_test_data.py \
        --source ~/Dropbox/ml4t/data --output ~/ml4t/test-data/data

    # One dataset, which is the common case when a schema gate goes red
    uv run python tests/create_test_data.py \
        --source ~/Dropbox/ml4t/data --output ~/ml4t/test-data/data \
        --dataset firm_characteristics

    # Show what would be written, touching nothing
    uv run python tests/create_test_data.py --source ... --output ... --dry-run

Never set PLOTLY_RENDERER=json here or in any wrapper: notebooks executed with the
JSON renderer emit no image/png, and the resulting figures do not render on GitHub.
This script writes no notebooks, but the shell wrapper used to, which is how that
debt was created.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class Dataset:
    # 中文说明
    # 一个测试数据生成单元。
    #
    # 属性：
    #     name: 供 ``--dataset`` 选择数据集的名称。
    #     description: 说明缩减后保留哪些数据，同样的说明也会写入清单。
    #     build: 以 ``build(source, output)`` 形式调用的可调用对象，返回它写入的
    #         文件列表。它接收根目录而非各文件的路径，因为有些
    #         数据集会生成多个输出文件。
    #     owns: 输出根目录下由此数据集独自负责的文件或目录路径。
    #         ``--clean`` 只删除这些路径。如果数据集与其他流程生成的
    #         文件共用一个目录，就必须逐一列出自己生成的文件，
    #         不能列出整个
    #         目录。
    #     budget: 清单中描述缩减方式的 ``subsets`` 条目（例如
    #         ``{"max_entities": 200}``）。该条目原样写入清单。
    #     entities: 生成的测试数据必须满足的 ``{path: (column, count)}``，取自
    #         构建器自身的常量。必须与磁盘上的数据核对，因为只有实际数据才能暴露偏差：
    #         清单与 ``nasdaq100_minute_bars`` 构建器都写着六个代码，
    #         而测试数据实际包含十二个，
    #         因此只比较清单与构建器证明不了什么。
    """One fixture-generation unit.

    Attributes:
        name: Selector for ``--dataset``.
        description: What the reduction keeps, mirrored into the manifest.
        build: Callable invoked as ``build(source, output)``; returns the list of
            files it wrote. Receives the roots, not per-file paths, because some
            datasets fan out to several outputs.
        owns: Paths under the output root, files or directories, that this dataset
            is solely responsible for. ``--clean`` removes exactly these and
            nothing else, so a dataset that shares a directory with an artifact it
            does not generate must name the individual files rather than the
            directory.
        budget: Manifest ``subsets`` entry describing the reduction (e.g.
            ``{"max_entities": 200}``). Recorded verbatim in the manifest.
        entities: ``{path: (column, count)}`` the built fixture has to carry, taken
            from the builder's own constants. Checked against the data on disk, which
            is the only place the drift shows: the manifest and the
            ``nasdaq100_minute_bars`` builder agreed with each other on six symbols
            while the fixture carried twelve, so comparing the two proved nothing.
    """

    name: str
    description: str
    build: Callable[[Path, Path], list[Path]]
    owns: tuple[Path, ...]
    budget: dict[str, object] = field(default_factory=dict)
    entities: dict[str, tuple[str, int]] = field(default_factory=dict)


# --- 公司特征 -----------------------------------------------------
#
# Chen-Pelger-Zhu 发布的归档为每个数据划分提供一个稠密的（日期，公司，变量）
# 张量。公司轴用位置标识公司，同一位置*在同一划分内*始终对应同一家公司。
# 只有张量保留了这种匿名公司标识，同一归档中的 RetChar.csv 已将其丢弃。
# 因此，测试数据由 data/equities/firm_characteristics/download.py 中的标准转换器
# 从张量生成，不使用 CSV 或全量 Parquet 文件
# （这些文件早于采用 symbol 的数据结构：
# 只有 `date`，没有 `symbol`，加载器会拒绝读取）。

FIRM_CHAR_SPLITS = (
    # （数据划分，张量文件名，代码命名空间偏移量） -- 偏移量与
    # convert_to_parquet 一致。归档未提供跨划分的公司映射，因此各命名空间
    # 互不重叠，以免误以为可以按公司标识跨划分关联。
    ("train", "Char_train.npz", 0),
    ("valid", "Char_valid.npz", 1_000_000),
    ("test", "Char_test.npz", 2_000_000),
)
FIRM_CHAR_MAX_ENTITIES = 200


def _firm_char_tensor_dir(source: Path) -> Path:
    # 中文说明
    # 在生产数据根目录下查找公司特征张量。
    #
    # 实际存在两种目录布局：download.py 的解压程序生成的布局
    # （会移除多余的 ``datasets/`` 外层目录），以及手动运行 ``unzip``
    # 得到的布局（会保留该目录）。这里兼容两种布局，因为归档自带的说明
    # 要求读者手动解压。
    """Locate the characteristic tensors under a production data root.

    Two layouts exist in the wild: the one download.py's extractor produces (it
    strips a redundant ``datasets/`` wrapper) and the one a manual ``unzip``
    leaves behind (it does not). Both are read here because the manual path is
    what the archive's own instructions tell readers to do.
    """
    base = source / "equities" / "firm_characteristics" / "dl_asset_pricing"
    for candidate in (base / "char", base / "datasets" / "char"):
        if all((candidate / filename).exists() for _, filename, _ in FIRM_CHAR_SPLITS):
            return candidate
    raise FileNotFoundError(
        f"Characteristic tensors not found under {base} (looked in char/ and "
        "datasets/char/). Fetch them with "
        "data/equities/firm_characteristics/download.py."
    )


def build_firm_characteristics(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 按公司进行子采样，写入四个标准的公司特征 Parquet 文件。
    #
    # 每个数据划分保留观测次数最多的 ``FIRM_CHAR_MAX_ENTITIES`` 家公司，因此每家
    # 入选公司都保有完整的时间序列。如果改为按日期采样，就会打散面板：
    # 同一家公司可能在相邻月份时有时无，下游的每个交叉验证折、滞后项和
    # 横截面排名都会基于不同且不稳定的
    # 横截面计算。
    """Write the four canonical firm-characteristics parquets, subsampled by firm.

    Keeps the ``FIRM_CHAR_MAX_ENTITIES`` most-observed firms per split, so each
    retained firm carries its full time series. Subsampling per date instead would
    shred the panel: a firm would appear and vanish across adjacent months, and
    every downstream fold, lag and cross-sectional rank would be computed over a
    different, unstable cross-section.
    """
    from data.equities.firm_characteristics.download import _characteristic_frame

    tensor_dir = _firm_char_tensor_dir(source)
    out_dir = output / "equities" / "firm_characteristics"
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    split_frames: list[pl.DataFrame] = []
    for split, filename, offset in FIRM_CHAR_SPLITS:
        frame = _characteristic_frame(tensor_dir / filename, split, offset)
        keep = (
            frame.group_by("symbol")
            .len()
            # 观测次数相同时按代码排序，使生成的测试数据逐比特可复现。
            .sort(["len", "symbol"], descending=[True, False])
            .head(FIRM_CHAR_MAX_ENTITIES)
            .get_column("symbol")
        )
        subsampled = frame.filter(pl.col("symbol").is_in(keep.implode()))
        path = out_dir / f"firm_characteristics_{split}.parquet"
        subsampled.write_parquet(path)
        split_frames.append(subsampled)
        written.append(path)
        # 显示文字：`{split}`: `{len(subsampled):,}` 行，`{subsampled['symbol'].n_unique()}` 家公司，`{subsampled['timestamp'].n_unique()}` 个日期 (`{path.stat().st_size / 1000000.0:.1f}` MB)
        print(
            f"    {split}: {len(subsampled):,} rows, "
            f"{subsampled['symbol'].n_unique()} firms, "
            f"{subsampled['timestamp'].n_unique()} dates "
            f"({path.stat().st_size / 1e6:.1f} MB)"
        )

    # load_firm_characteristics(split="all") 直接读取此文件，不会拼接各数据划分，
    # 因此必须将合并结果写入磁盘。
    all_path = out_dir / "firm_characteristics_all.parquet"
    pl.concat(split_frames).write_parquet(all_path)
    written.append(all_path)
    # 显示文字：全部：`{sum((len(f) for f in split_frames)):,}` 行 (`{all_path.stat().st_size / 1000000.0:.1f}` MB)
    print(
        f"    all: {sum(len(f) for f in split_frames):,} rows ({all_path.stat().st_size / 1e6:.1f} MB)"
    )
    return written


# --- 机构持仓 (13F) ---------------------------------------------

_13F_DIR = Path("equities") / "positioning" / "13f"

# 下列各列是 data/equities/positioning/13f_download.py 生成的每个文件
# 按下游程序要求应具备的标准列。只验证一个文件还不够：
# 这三个文件一同生成，其中任何一个的旧副本都会带来不同的数据结构，
# 而不只是数据量变小。具体来说，缺少 holdings.put_call 或 holdings.report_date 时，
# 22_rag/07 会拒绝运行（report_date 表示 SEC 申报所涵盖的报告期，
# 与 filing_date 不同；put_call 标记期权头寸，
# 笔记本据此将其与股票持仓区分开来）。此外，
# 10_text_feature_engineering/02 会读取 stock_features.issuer_name，旧版生成程序
# 将这一列命名为 `issuer`。
#
# 按文件分别列出所需列，以便错误信息指出哪个文件已过时。
# 测试数据特意省略了共同持仓矩阵：笔记本会根据持仓计算该矩阵，
# 而生产环境中的 .npy 文件大小为 255MB。
_13F_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "institutional_holdings.parquet": (
        "cik",
        "accession_no",
        "cusip",
        "issuer",
        "shares",
        "value_thousands",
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
    # 列出 build_features_and_matrix 输出的所有列，包括下游程序未明确引用的列。
    # 22_rag/07 会重建此数据帧，并用
    # assert_frame_equal 比较新旧数据帧，检查整个数据结构。因此，如果源数据缺少
    # 一个派生列，只检查部分列就会在这里放行，直到笔记本执行一致性断言时
    # 才会失败。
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
_13F_FILES = tuple(_13F_REQUIRED_COLUMNS)


def _load_13f_producer():
    # 中文说明
    # 按路径导入 data/equities/positioning/13f_download.py。
    #
    # 文件名以数字开头，因此无法通过 import
    # 语句导入。
    """Import data/equities/positioning/13f_download.py by path.

    Its filename starts with a digit, so it cannot be reached by an import
    statement.
    """
    path = REPO_ROOT / "data" / "equities" / "positioning" / "13f_download.py"
    spec = importlib.util.spec_from_file_location("ml4t_13f_download", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"13F producer not found at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_derived_13f_matches_holdings(source_dir: Path) -> None:
    # 中文说明
    # 根据持仓重建关系边和股票特征，并要求结果与已存数据相等。
    #
    # 如果只检查列名，沿用旧版生成程序的数据类型、列顺序或数值的文件
    # 也能通过。22_rag/07 会重建这两个数据帧，再用 ``assert_frame_equal``
    # 比较上述各项，因此这里也要做同样的比较，在旧副本进入测试数据集之前
    # 就发现问题，而不必等到章节测试因读取旧数据
    # 而失败。
    #
    # 重建以生成程序配置的机构集合为准，不取决于持仓数据中碰巧出现了哪些 CIK。
    # 若以持仓为准，即使文件漏掉十家机构中的一家，也能因内部一致而通过。
    # 这个构建器正是为了防止这种不易察觉的覆盖缺口，
    # 因为笔记本会按 CIK 请求全部十家机构的数据。
    # 传入配置的机构集合也能复现生成程序自身回退到上一季度的规则，
    # 这样，申报数据尚未齐全的季度就不会成为
    # 持仓变化比较中的任何一方。
    """Rebuild edges and stock features from the holdings and require equality.

    A column-name check passes an artifact whose dtypes, column order or values
    are those of an older producer generation. 22_rag/07 rebuilds both frames and
    compares them with ``assert_frame_equal``, which checks all of that, so the
    same comparison belongs here - before the stale copy enters the fixture set,
    rather than after a chapter job goes red against it.

    The rebuild is keyed on the producer's configured institution set, not on
    whichever CIKs the holdings happen to carry. Keyed on the holdings, a file
    missing one of the ten institutions is internally consistent and would pass,
    which is the silent coverage gap this builder exists to prevent: the notebook
    asks for all ten by CIK. Passing the configured set also reproduces the
    producer's own step-back rule, so a quarter that is still filling in cannot
    enter either side of the ownership-change comparison.
    """
    producer = _load_13f_producer()
    required_ciks = [cik for _, cik in producer.INSTITUTIONS]
    holdings = pl.read_parquet(source_dir / "institutional_holdings.parquet")
    if absent := sorted(set(required_ciks) - set(holdings["cik"].unique().to_list())):
        raise ValueError(
            f"Source 13F holdings at {source_dir} cover none of the filings of {absent}, "
            "which data/equities/positioning/13f_download.py requests by CIK. The fixture "
            "would be internally consistent and still miss an institution the notebook asks "
            "for; regenerate all three artifacts."
        )
    features, edges, *_ = producer.build_features_and_matrix(holdings, expected_ciks=required_ciks)
    for filename, rebuilt, keys in (
        ("institution_stock_edges.parquet", edges, ["institution_id", "stock_id"]),
        ("stock_features.parquet", features, ["cusip"]),
    ):
        stored = pl.read_parquet(source_dir / filename)
        try:
            assert_frame_equal(rebuilt.sort(keys), stored.sort(keys), check_row_order=True)
        except AssertionError as exc:
            raise ValueError(
                f"Source 13F artifact at {source_dir / filename} is not what the current "
                f"producer builds from institutional_holdings.parquet: {exc}. Regenerate "
                "all three artifacts with data/equities/positioning/13f_download.py."
            ) from exc


def build_institutional_holdings_13f(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 将生产环境中的 13F 文件原样复制到测试数据集中。
    #
    # 不做任何缩减。这些文件合计约三兆字节，而且笔记本按硬编码的 CIK
    # 列表筛选。因此，按机构进行任何子采样都有可能遗漏笔记本请求的 CIK，
    # 使原本用于验证数据结构的测试数据出现
    # 不易察觉的覆盖缺口。
    """Copy the production 13F artifacts into the fixture set verbatim.

    No reduction is applied. Together these are about three megabytes, and the
    notebook filters to a hardcoded CIK list, so any subsample keyed on
    institution risks dropping a CIK the notebook asks for and turning a schema
    fixture into a silent coverage gap.
    """
    source_dir = source / _13F_DIR
    for filename in _13F_FILES:
        src = source_dir / filename
        if not src.exists():
            raise FileNotFoundError(
                f"13F artifact not found at {src}. Fetch it with "
                "data/equities/positioning/13f_download.py."
            )

        names = set(pl.scan_parquet(src).collect_schema().names())
        if missing := sorted(set(_13F_REQUIRED_COLUMNS[filename]) - names):
            raise ValueError(
                f"Source 13F artifact at {src} is missing {missing}. It predates the "
                "canonical downloader; regenerate all three artifacts with "
                "data/equities/positioning/13f_download.py before building the fixture."
            )

    _require_derived_13f_matches_holdings(source_dir)

    written: list[Path] = []
    for filename in _13F_FILES:
        dst = output / _13F_DIR / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / filename, dst)
        rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
        # 显示文字：`{filename}`: `{rows:,}` 行 (`{dst.stat().st_size / 1000000.0:.1f}` MB)，已原样复制
        print(f"    {filename}: {rows:,} rows ({dst.stat().st_size / 1e6:.1f} MB), copied verbatim")
        written.append(dst)
    return written


# --- 纳斯达克 100 指数成分股分钟 K 线 ----------------------------------------------------
#
# 此测试数据按股票代码和交易日缩减，始终保留日内时间间隔。旧版保留了
# 每个交易日和每只股票，却每五分钟才取一条，因此 CI 按五分钟间隔运行
# 一分钟数据集：每个声明的预测期限实际都变成名义长度的五倍，
# `fwd_ret_5m` 换算后只有一根 K 线，微观结构章节分析的也是
# 交易所从未发布过的 K 线。预测期限是一段时长，笔记本通过测量
# 时间网格的间隔将其换算为 K 线根数；改变测试数据的时间网格，
# 就会改变每个下游程序实际计算的内容。
#
# 因此，选中的交易日完整保留原始的一分钟分辨率，包括延长交易时段；
# 03_market_microstructure 会按交易时段分析这些数据。交易日按连续区段保留，
# 而非每六个交易日取一个，因为本案例中的窗口并非都以单个交易日为界：
# 04_model_based_features 在 120 根 K 线的滚动窗口上拟合 HAR，在跨越隔夜间隔的
# 30 根 K 线窗口上拟合路径签名，笔记本正文也说明了由此产生的污染。
# 如果每六个交易日只取一个，每个隔夜间隔都会悄然变成
# 六个交易日的间隔。在连续区段内，间隔与生产数据
# 保持一致。
#
# 这些连续区段均匀分布在两年内，而非集中取一整块，因为案例研究会在
# 整个时间跨度内构建两个交叉验证折和一个留出集。只要某个输出文件
# 完全没有覆盖其中一折，validate_temporal_fold_coverage 就会失败。
#
# 最后一个自然季度不按步长采样，而是完整保留。第 18 章的四个笔记本
# 明确指定了 2021-10-01..2021-12-31，并在此期间用 20 个交易日的滚动窗口
# 进行估计。如果对该季度也按步长采样，这些笔记本就没有可供估计的窗口。
# 各笔记本对该季度数据的要求及其出处
# 如下：
#
# 02_spread_estimation           CS_WINDOW = ROLL_WINDOW = 每个代码 20 行日频数据，
# 且同时满足两项窗口要求的代码数 >= 2。
# 03_market_impact_calibration   归一化 Huber 系数为正的代码数 >= 4
# （`len(lambda_cross) < 4` 时抛出异常）。
# 在测试数据的六个代码上测得：
# 整个季度有 5 个符合条件，季度内每个较短的
# 窗口都恰好有 4 个，因为
# MSFT 在整个季度的系数为 +0.001，
# 而在其中任何较短区间内均为负值。
# 07_ml4t_volume_participation   CALIBRATION_SESSIONS = 20，即 AAPL 在
# `execution_sessions[0]` 之前须有这么多个完整交易日。
# 11_cost_cliff                  SPREAD_START_DATE..SPREAD_END_DATE，即
# 仅限 2021 年 12 月。
#
# 决定最小样本量的是 03 的要求，也只有这一项无法靠保留季度中的部分数据
# 来满足。因此，64 个交易日是满足全部四项要求的最小样本。
# 分界日期之前仍保留原先选中的交易日，因此微观结构案例研究
# 读取的数据完全不变。

NASDAQ100_MINUTE_DIR = Path("equities") / "market" / "nasdaq100" / "minute_bars"
# 保留十二只股票，而非六只。六只股票不足以进行多空横截面参数扫描：signals.py
# 将每侧的股票数限制为 n_assets // 2，因此 nasdaq100_microstructure 的
# top_k_grid 中最小的 k 值 5 也需要十只不同的股票。只有六只时，
# 测试数据每侧最多只能交易三只，CI 却登记了实际并未运行的 top_k=5 配置。
# 新增的六只是尚未入选的纳斯达克 100 指数成分股中成交量最高的股票，
# 使扩充后的横截面具有更大的差异性，而非再添六只处于同一市场状态的股票。
NASDAQ100_MINUTE_SYMBOLS = (
    "AAPL", "AMD", "AMZN", "CMCSA", "CSCO", "FB",
    "GOOGL", "INTC", "MSFT", "QCOM", "SIRI", "TSLA",
)  # fmt: skip
# GitHub 拒绝超过 100 MB 的 blob 对象，而扩充后的 year=2021 整体达 142 MB。因此，
# 每年的数据按下方指定的块数写入，每块包含一段连续的交易日。load_nasdaq100_bars
# 在 Hive 根目录下匹配 '**/*.parquet'，所以拆分后的数据读回时仍是一个面板。
NASDAQ100_MINUTE_PARTS_PER_YEAR = 2
NASDAQ100_MINUTE_MAX_BLOB_BYTES = 100_000_000
# 原注释说，每跳过六个区段便保留连续六个交易时段，又将这一频率概括为每六周保留一周。这样，测试数据中有五分之一的交易时段，其前一个时段恰好也是实际市场中的前序时段。
# 译注：这两种间隔说法不完全一致。下方实现按六个交易时段划为一段，以六段为步长选取，因此每六段保留一段。
NASDAQ100_MINUTE_RUN_SESSIONS = 6
NASDAQ100_MINUTE_RUN_STRIDE = 6
# 从这个日期起，所有交易日都完整保留，不受采样步长影响。
# 第 18 章明确指定了这个季度，参见上方注释。
NASDAQ100_MINUTE_DENSE_FROM = date(2021, 10, 1)


def _session_runs(sessions: pl.Series, run: int, stride: int, dense_from: date) -> pl.Series:
    # 中文说明
    # 每 ``stride`` 个区段取一个，每段含 ``run`` 个交易日；从 ``dense_from`` 起保留所有交易日。
    """Every ``stride``-th run of ``run`` sessions, then every session from ``dense_from``."""
    strided = sessions.filter(sessions < dense_from)
    keep: list = []
    for start in range(0, len(strided) - run + 1, run * stride):
        keep.extend(strided[start : start + run].to_list())
    keep.extend(sessions.filter(sessions >= dense_from).to_list())
    return pl.Series("date", keep, dtype=sessions.dtype)


def _contiguous_session_blocks(sessions: pl.Series, parts: int) -> list[pl.Series]:
    # 中文说明
    # 将已排序的交易日拆成 ``parts`` 个连续且大小近似的块。
    #
    # 各块沿日期轴连续，因此每块对应一个日期区间，日期不会交错分布：
    # 读者打开一个文件就能看到面板中连续的一段，
    # 而且仅凭交易日列表即可复现这一划分。
    """Split sorted sessions into ``parts`` contiguous, near-equal blocks.

    Contiguous on the date axis so each part is a date range rather than a stripe:
    a reader who opens one file sees a continuous stretch of the panel, and the
    split is reproducible from the session list alone.
    """
    total = len(sessions)
    size = -(-total // parts)  # 向上取整，把不足一整块的部分留到最后
    return [sessions[start : start + size] for start in range(0, total, size)]


def build_nasdaq100_minute_bars(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 每六周保留一周的交易日，另完整保留最后一个季度，时间间隔均为一分钟。
    """One week of sessions in six, plus the final quarter whole, at one-minute spacing."""
    source_dir = source / NASDAQ100_MINUTE_DIR
    if not source_dir.exists() or not list(source_dir.glob("year=*")):
        raise FileNotFoundError(
            f"NASDAQ-100 minute bars not found at {source_dir}. Build them with "
            "data/equities/market/algoseek_convert.py."
        )

    # 不启用 hive_partitioning：生产数据采用 year=/month= 目录布局，将它们读为列
    # 会多出下游测试数据使用方并不预期的两列。
    lf = pl.scan_parquet(source_dir / "**/*.parquet", hive_partitioning=False).filter(
        pl.col("symbol").is_in(NASDAQ100_MINUTE_SYMBOLS)
    )
    sessions = lf.select("date").unique().collect()["date"].sort()
    keep = _session_runs(
        sessions,
        NASDAQ100_MINUTE_RUN_SESSIONS,
        NASDAQ100_MINUTE_RUN_STRIDE,
        NASDAQ100_MINUTE_DENSE_FROM,
    )
    frame = lf.filter(pl.col("date").is_in(keep.implode())).collect().sort("symbol", "timestamp")

    # 只有缩减后的时间网格与生产数据一致，缩减才合理。
    # 这里采用与笔记本相同的测量方式：对同一股票在同一交易日内的相邻记录
    # 计算时间间隔，所有间隔都必须恰好为一分钟。
    gap = pl.col("timestamp") - pl.col("timestamp").shift(1).over("symbol", "date")
    spacing = frame.select(gap.drop_nulls().unique().alias("gap"))["gap"].to_list()
    if spacing != [timedelta(minutes=1)]:
        raise ValueError(f"fixture grid is not one-minute within a session: {sorted(spacing)}")

    # 先写入暂存目录，等到所有分块都已写完且均未超过 blob 大小上限，再移到
    # 目标位置。Hive 根目录必须清空，因为加载器在其中匹配 '**/*.parquet'，
    # 上次生成时遗留的分块会被悄然并入面板，而不会被替换。
    # 但如果在构建前就清空目录，一旦发现某个分块过大而无法推送，
    # 测试数据可能一根 K 线都不剩，
    # 也可能只剩半年的数据。
    root = output / NASDAQ100_MINUTE_DIR
    staging = root.parent / f"{root.name}.staging"
    if staging.is_dir():
        shutil.rmtree(staging)

    staged: list[Path] = []
    for year, year_frame in frame.group_by(pl.col("date").dt.year(), maintain_order=True):
        sessions_in_year = year_frame["date"].unique().sort()
        blocks = _contiguous_session_blocks(sessions_in_year, NASDAQ100_MINUTE_PARTS_PER_YEAR)
        for index, block in enumerate(blocks):
            part = year_frame.filter(pl.col("date").is_in(block.implode()))
            dst = staging / f"year={year[0]}" / f"data-{index:02d}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            part.write_parquet(dst)
            size = dst.stat().st_size
            if size > NASDAQ100_MINUTE_MAX_BLOB_BYTES:
                shutil.rmtree(staging)
                raise ValueError(
                    f"year={year[0]} part {index} is {size / 1e6:.1f} MB, above GitHub's "
                    f"100 MB blob limit. Raise NASDAQ100_MINUTE_PARTS_PER_YEAR above "
                    f"{NASDAQ100_MINUTE_PARTS_PER_YEAR}."
                )
            # 显示文字：year=`{year[0]}` 分块 `{index}`: `{len(part):,}` 行 (`{size / 1000000.0:.1f}` MB)，`{part['date'].n_unique()}` 个交易日，`{part['symbol'].n_unique()}` 个代码
            print(
                f"    year={year[0]} part {index}: {len(part):,} rows ({size / 1e6:.1f} MB), "
                f"{part['date'].n_unique()} sessions, {part['symbol'].n_unique()} symbols"
            )
            staged.append(dst)

    if root.is_dir():
        shutil.rmtree(root)
    staging.rename(root)
    return [root / path.relative_to(staging) for path in staged]


# --- 标普 500 成分股 K 线及以这些行情数据为基础构建的期权链 -------------------
#
# 这四项输出必须配套才有意义：股票 K 线包含证券标识，
# sp500_equity_option_analytics 的每个窗口都限定在同一证券内；每日跨式组合面板列出
# sp500_options 交易的合约，而这些合约的权利金取自原始期权链。
# 以前分别生成这些数据，导致测试数据的跨式组合面板包含 22 个标的，
# 原始期权链却只能为其中 8 个定价，因此其余
# 14 个标的的 `ret_to_expiry` 均为空值，没有一个日期能凑齐
# 阶段 04 的 IC 筛选所需的十只股票。
#
# 标的集合包含测试数据原有的 23 只股票，另加七只数据覆盖完整的大盘股。
# 样本规模由两个最低要求决定，两者都按单个日期的横截面衡量，
# 而非按全期总数衡量：
#
# sp500_options/04_model_based_features   MIN_SYMBOLS_PER_DATE = 10，即当日至少有这么多只股票
# 有报价，才计算该日的 IC。
# sp500_equity_option_analytics/01        cross_sectional_persistence 的
# min_entities = 20，即至少有这么多只证券同时出现在
# 一对决策日期。
#
# 选取三十个标的后，样本中每个日期的波动率曲面都包含 26 至 28 个标的，
# 两项要求都有充足余量，而非仅多出一两个标的。新增的七只股票都具有完整覆盖，
# 原有 23 只全部保留，因此凡是按代码指定股票的地方
# 都不受影响。

SP500_DIR = Path("equities") / "market" / "sp500"
SP500_SYMBOLS = (
    "AAL", "AAPL", "AMD", "AMZN", "BA", "BAC", "C", "CHK", "CMCSA", "CSCO",
    "DIS", "F", "FB", "FCX", "FTR", "GE", "GOOG", "GOOGL", "INTC", "JPM",
    "MSFT", "MU", "NFLX", "NVDA", "PFE", "T", "TSLA", "UNH", "WFC", "XOM",
)  # fmt: skip
# 这是 01_feasibility_analysis 进行测量所需的最低数量。这里用断言检查，
# 以免今后缩减测试数据时不知不觉跌破该下限。
SP500_MIN_SURFACE_SYMBOLS_PER_DATE = 20

SP500_BARS = SP500_DIR / "daily_bars.parquet"
SP500_SURFACE = SP500_DIR / "options_surface_daily.parquet"
SP500_STRADDLES = SP500_DIR / "options_straddles_daily.parquet"
SP500_RAW_CHAIN = SP500_DIR / "options_straddles_raw"

# 这是 `_label_artifacts.py` 查找所持合约使用的键，也是筛选原始期权链的键：
# 只有每日面板选中了某行对应的合约，才保留该行。
_CONTRACT_KEYS = ["symbol", "strike", "expiration"]


def build_sp500_options(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 写入标普 500 成分股 K 线、隐含波动率曲面、跨式组合面板及原始期权链。
    #
    # 各项数据均从生产文件中筛选出 ``SP500_SYMBOLS`` 对应的记录，原始期权链
    # 还要进一步筛选，仅保留跨式组合面板选中的合约。
    # 正是这一步使期权链的规模可控：生产数据从合约首次挂牌起就保留平值区间内的
    # 所有行权价，而后续只读取实际建立跨式头寸所用的合约。
    # ``_label_artifacts`` 读取建仓和平仓权利金，``_straddle_moves`` 读取权利金的
    # 变化路径，持有至到期回测则读取合约的整个存续期。
    # 其他数据只会增加体积。
    """Write the S&P 500 share bars, IV surface, straddle panel and raw chains.

    Each is the production artifact filtered to ``SP500_SYMBOLS``, except the raw
    chain, which is additionally reduced to the contracts the straddle panel
    selects. That reduction is what keeps the chain affordable: production carries
    every strike in the ATM band from first listing, and only the ones a straddle
    is actually entered on are ever read back - by ``_label_artifacts`` for the
    entry and exit premiums, by ``_straddle_moves`` for the premium path, and by
    the hold-to-maturity backtest for the lifecycle. Everything else is weight.
    """
    out_dir = output / SP500_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = list(SP500_SYMBOLS)
    written: list[Path] = []

    def _subset(rel: Path) -> pl.DataFrame:
        path = source / rel
        if not path.exists():
            raise FileNotFoundError(
                f"{rel} not found under {source}. Build it with "
                "data/equities/market/sp500/materialize_options.py."
            )
        return pl.scan_parquet(path).filter(pl.col("symbol").is_in(keep)).collect()

    bars = _subset(SP500_BARS)
    # sec_id 标识一条价格序列，股票期权分析案例中的每个回溯窗口
    # 都限定在该序列内。如果测试数据给两个股票代码分配相同的 sec_id，
    # 就会在本应只包含一家公司的窗口中混入两家公司的数据；上一版为 AMZN、GOOG
    # 和 GOOGL 分配的 sec_id 都是 0。
    # 检查条件是“一个 sec_id 对应一个股票代码”，而非“任意两行的 (sec_id,
    # timestamp) 均不相同”：历史区间不重叠的两个代码可共用一个标识而不产生重复的组合键，
    # 但两家公司的数据仍会落入同一个窗口。
    # 反过来则是允许的，而且确有实例：这里的 DIS 有两个 sec_ids，表示证券发生了变更，
    # 这正是设置该标识的用意。
    collisions = (
        bars.group_by("sec_id")
        .agg(pl.col("symbol").unique().alias("symbols"))
        .filter(pl.col("symbols").list.len() > 1)
    )
    if collisions.height:
        raise ValueError(f"sec_id does not identify a price series: {collisions.to_dicts()}")
    bars.write_parquet(output / SP500_BARS)
    written.append(output / SP500_BARS)
    # 显示文字：daily_bars: `{bars.height:,}` 行，`{bars['symbol'].n_unique()}` 个代码，`{bars['sec_id'].n_unique()}` 只证券
    print(
        f"    daily_bars: {bars.height:,} rows, {bars['symbol'].n_unique()} symbols, "
        f"{bars['sec_id'].n_unique()} securities"
    )

    surface = _subset(SP500_SURFACE)
    per_date = (
        surface.drop_nulls("iv_30_atm").group_by("date").agg(pl.col("symbol").n_unique().alias("n"))
    )
    if (thin := per_date.filter(pl.col("n") < SP500_MIN_SURFACE_SYMBOLS_PER_DATE)).height:
        raise ValueError(
            f"{thin.height} dates carry fewer than {SP500_MIN_SURFACE_SYMBOLS_PER_DATE} "
            f"quoted surfaces, the floor 01_feasibility_analysis measures at "
            f"(thinnest {thin['n'].min()})"
        )
    surface.write_parquet(output / SP500_SURFACE)
    written.append(output / SP500_SURFACE)
    # 显示文字：options_surface_daily: `{surface.height:,}` 行，每个日期有 `{per_date['n'].min()}` 至 `{per_date['n'].max()}` 个代码
    print(
        f"    options_surface_daily: {surface.height:,} rows, "
        f"{per_date['n'].min()} to {per_date['n'].max()} symbols per date"
    )

    straddles = _subset(SP500_STRADDLES)
    # 跨式组合的两条腿必须是一对行权价和到期日均相同的合约，否则就不构成跨式组合。
    # 这份测试数据使用的版本早于配对修复，其中 11% 的行所报的看跌期权
    # 与配对看涨期权的行权价或到期日不同。
    unpaired = straddles.filter(
        (pl.col("strike") != pl.col("put_strike"))
        | (pl.col("expiration") != pl.col("put_expiration"))
    )
    if unpaired.height:
        raise ValueError(
            f"{unpaired.height} of {straddles.height} straddle rows pair legs at a "
            "different strike or expiration"
        )
    straddles.write_parquet(output / SP500_STRADDLES)
    written.append(output / SP500_STRADDLES)
    # 显示文字：options_straddles_daily: `{straddles.height:,}` 行，`{straddles['symbol'].n_unique()}` 个标的
    print(
        f"    options_straddles_daily: {straddles.height:,} rows, "
        f"{straddles['symbol'].n_unique()} underlyings"
    )

    contracts = straddles.select(_CONTRACT_KEYS).unique()
    chain = (
        pl.scan_parquet(source / SP500_RAW_CHAIN / "year=*.parquet", hive_partitioning=False)
        .join(contracts.lazy(), on=_CONTRACT_KEYS, how="semi")
        .collect()
        .sort("date", "symbol", "expiration", "call_put", "strike")
    )
    # 逐合约、逐条腿检查，而非按标的检查。`_label_artifacts` 按完整的
    # (symbol, strike, expiration) 键关联，并读取看涨和看跌期权。因此，如果某个代码
    # 在期权链中保留了一份合约却丢失了另一份，缺失合约对应的每一行
    # 仍会得到空的权利金，而代码层面的检查却能通过。
    # 此前面板有 22 个标的、期权链只覆盖 8 个，不过是这一问题最粗粒度的表现。
    uncovered = contracts.join(chain.select(_CONTRACT_KEYS).unique(), on=_CONTRACT_KEYS, how="anti")
    if uncovered.height:
        raise ValueError(
            f"{uncovered.height} of {contracts.height} contracts the straddle panel "
            f"selects have no row in the raw chain, e.g. {uncovered.head(3).to_dicts()}"
        )
    one_legged = (
        chain.group_by(_CONTRACT_KEYS)
        .agg(pl.col("call_put").n_unique().alias("legs"))
        .filter(pl.col("legs") < 2)
    )
    if one_legged.height:
        raise ValueError(
            f"{one_legged.height} selected contracts carry only one leg in the raw "
            f"chain, e.g. {one_legged.head(3).to_dicts()}"
        )

    raw_dir = output / SP500_RAW_CHAIN
    raw_dir.mkdir(parents=True, exist_ok=True)
    for (year,), part in chain.group_by(pl.col("date").dt.year(), maintain_order=True):
        dst = raw_dir / f"year={year}.parquet"
        part.write_parquet(dst)
        written.append(dst)
        # 显示文字：options_straddles_raw year=`{year}`: `{len(part):,}` 行 (`{dst.stat().st_size / 1000000.0:.1f}` MB)
        print(
            f"    options_straddles_raw year={year}: {len(part):,} rows "
            f"({dst.stat().st_size / 1e6:.1f} MB)"
        )
    return written


# --- 交易所交易基金 ---------------------------------------------------------------------
#
# 生产面板包含 100 个代码，测试数据包含其中这 56 个。当初的选择规则
# 没有留存，因此以这份清单为准。构建器必须复现的是日期列：生产数据将 `timestamp`
# 存为时间部分为午夜的 Datetime，测试数据则将其存为 Date。
# 类型转换是唯一的区别：将生产数据筛选到这 56 个代码，得到的正好是
# 测试数据中的 274,037 行，
# 每个值也都一致。

ETF_DIR = Path("etfs") / "market"
ETF_UNIVERSE = ETF_DIR / "etf_universe.parquet"
ETF_UNIVERSE_UNADJUSTED = ETF_DIR / "etf_universe_unadjusted.parquet"
ETF_METADATA = ETF_DIR / "etf_universe_metadata.json"
ETF_SYMBOLS = (
    "AGG",
    "BND",
    "DBC",
    "DIA",
    "DVY",
    "EEM",
    "EFA",
    "EMB",
    "EWA",
    "EWC",
    "EWG",
    "EWH",
    "EWI",
    "EWJ",
    "EWL",
    "EWN",
    "EWP",
    "EWQ",
    "EWT",
    "EWU",
    "EWW",
    "EWZ",
    "FXI",
    "GLD",
    "HYG",
    "IAU",
    "IEF",
    "IEFA",
    "IEMG",
    "IWM",
    "KRE",
    "LQD",
    "MDY",
    "QQQ",
    "SHY",
    "SLV",
    "SMH",
    "SPY",
    "TIP",
    "TLT",
    "USO",
    "VEA",
    "VNQ",
    "VTV",
    "VUG",
    "VWO",
    "XLB",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLRE",
    "XLU",
    "XLV",
    "XLY",
)


def build_etfs(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 为 ``ETF_SYMBOLS`` 写入复权和未复权的 ETF 面板。
    #
    # `timestamp` 的类型转换会影响比较结果：`utils.data_quality` 和第 2 章的
    # 笔记本会将这一列与 `date` 类型的日历日期进行比较。时间为午夜的 Datetime
    # 即使显示为同一天，与相应的 Date 比较也不相等。
    #
    # 配套的元数据文件会重新生成，而非直接复制。没有程序读取该文件；
    # 仓库中只有 `data/etfs/market/download.py` 引用它，用途也是写入。
    # 但旧测试数据附带的元数据采用生产环境已弃用的分类结构，描述的是 50 个代码，
    # 与测试数据实际包含的 56 个代码
    # 不符。
    """Write the adjusted and unadjusted ETF panels for ``ETF_SYMBOLS``.

    The `timestamp` cast is not cosmetic: `utils.data_quality` and the chapter-2
    notebooks compare this column against `date`-typed calendars, and a Datetime
    at midnight compares unequal to the Date it prints as.

    The metadata sidecar is rewritten rather than copied. Nothing reads it -
    `data/etfs/market/download.py` is the only file in the repository that names
    it, and it writes it - but the one the fixture shipped described 50 tickers in
    a category schema production no longer uses, so it was a false statement about
    a fixture carrying 56.
    """
    keep = list(ETF_SYMBOLS)
    written: list[Path] = []
    (output / ETF_DIR).mkdir(parents=True, exist_ok=True)

    for rel in (ETF_UNIVERSE, ETF_UNIVERSE_UNADJUSTED):
        panel = (
            pl.scan_parquet(source / rel)
            .filter(pl.col("symbol").is_in(keep))
            .with_columns(pl.col("timestamp").cast(pl.Date))
            .collect()
        )
        missing = sorted(set(keep) - set(panel["symbol"].unique().to_list()))
        if missing:
            raise ValueError(f"{rel}: production carries no rows for {missing}")
        panel.write_parquet(output / rel)
        written.append(output / rel)
        # 显示文字：`{rel.name}`: `{panel.height:,}` 行，`{panel['symbol'].n_unique()}` 个代码
        print(f"    {rel.name}: {panel.height:,} rows, {panel['symbol'].n_unique()} symbols")

    # 根据测试数据生成元数据，不通过删减生产副本生成。生产副本中的
    # `name` 写的是另一个标的池的数量，`dictionary_file`
    # 指向测试数据目录之外的绝对路径。如果只缩小 `categories` 的范围，
    # 这两项都会原样留下。
    source_categories = json.loads((source / ETF_METADATA).read_text()).get("categories", {})
    categories = {
        category: [ticker for ticker in tickers if ticker in set(keep)]
        for category, tickers in source_categories.items()
    }
    uncategorized = sorted(set(keep) - {t for tickers in categories.values() for t in tickers})
    (output / ETF_METADATA).write_text(
        json.dumps(
            {
                "name": f"ML4T {len(keep)}-ETF CI fixture",
                "version": "1.0",
                "description": (
                    "The ETF universe the test-data repository ships, written by "
                    "tests/create_test_data.py from the production panel."
                ),
                "total_tickers": len(keep),
                "range": {
                    "start": str(panel["timestamp"].min()),
                    "end": str(panel["timestamp"].max()),
                    "frequency": "daily",
                },
                "categories": {c: tickers for c, tickers in categories.items() if tickers},
                "uncategorized": uncategorized,
            },
            indent=2,
        )
        + "\n"
    )
    written.append(output / ETF_METADATA)
    return written


# --- 加密货币永续合约 --------------------------------------------------------
#
# 从生产数据的 19 个永续合约中选取 10 个，覆盖小时 K 线、8 小时
# 溢价指数和资金费率。
#
# 选十个并非为了凑整，而是因为这是实现案例所声明方案所需的最小横截面规模。
# `config/setup.yaml` 对多空策略扫描 `top_k_grid [3, 5, 10]` 和
# `quantile_grid [5]`。如果无法为 top-k 的多空两侧分配互不重叠的标的
# （`2k > tradeable`），或持仓会囊括整个横截面（`k >= tradeable`），
# `case_studies/utils/sweep_config.py::get_entry_schemes_for` 就会剔除该 top-k 方案。
# 标的数少于 `2 * n_quantiles` 时，它也会剔除分位数组这一维度。
# 只有五个标的时，每种方案都触发了上述某个条件，参数扫描无方案可运行，
# 表现为 `13_backtest` 拒绝运行，其下游的四个笔记本也随之失败。
# 标的数达到十个时，k=3 和
# k=5 都能构建多空组合，五分位分组也恰好达到最低标的数量要求，因此这组测试数据
# 既能检验集中持仓和分散持仓两端的方案，也能检验按分位数组建仓的方案。
# 如果只保留六个标的，仅凭 k=3 就能让回测运行，但读者实际运行的三种方案中，
# 测试数据只能检验一种。
#
# 这十个是十九个合约中存续时间最长的。按起始日期从晚到早排列，第五个始于
# 2020-08-13，因此在测试数据的时间窗口内，面板接近矩形；开头各合约数据
# 参差不齐的阶段很短，不至于主导第一个交叉验证折。
#
# 测试 K 线的截止时间比另外两个文件及生产数据早两天。这是最初截取测试数据的
# 位置，之所以明确声明并保留这一边界，是因为 `intermediates/crypto_perps_funding`
# 就是基于这些 K 线生成的。如果延长 K 线却不重新生成中间结果，输入中就会出现
# 没有任何标签、特征或交叉验证折覆盖的行，正如 cme_futures 中日期为周六的行
# 曾造成的情况。溢价指数和资金费率均延续到各自生产数据的最后一行，
# 超出最后一根 K 线的尾部数据在关联时
# 没有匹配项。

CRYPTO_DIR = Path("crypto") / "market"
CRYPTO_PERPS = CRYPTO_DIR / "perps_1h.parquet"
CRYPTO_PREMIUM = CRYPTO_DIR / "premium_index_8h.parquet"
CRYPTO_FUNDING = CRYPTO_DIR / "funding_rate.parquet"
CRYPTO_SYMBOLS = (
    "ADAUSDT",
    "ATOMUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "COMPUSDT",
    "DOGEUSDT",
    "ETHUSDT",
    "LINKUSDT",
    "MKRUSDT",
    "XRPUSDT",
)
CRYPTO_PERPS_END = datetime(2025, 12, 29, 23, 0, tzinfo=UTC)


def build_crypto(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 写入 ``CRYPTO_SYMBOLS`` 的永续合约 K 线、溢价指数和资金费率。
    """Write the perpetual bars, premium index and funding rate for ``CRYPTO_SYMBOLS``."""
    keep = list(CRYPTO_SYMBOLS)
    written: list[Path] = []
    (output / CRYPTO_DIR).mkdir(parents=True, exist_ok=True)

    for rel, end in (
        (CRYPTO_PERPS, CRYPTO_PERPS_END),
        (CRYPTO_PREMIUM, None),
        (CRYPTO_FUNDING, None),
    ):
        frame = pl.scan_parquet(source / rel).filter(pl.col("symbol").is_in(keep))
        if end is not None:
            frame = frame.filter(pl.col("timestamp") <= end)
        panel = frame.collect()
        missing = sorted(set(keep) - set(panel["symbol"].unique().to_list()))
        if missing:
            raise ValueError(f"{rel}: production carries no rows for {missing}")
        panel.write_parquet(output / rel)
        written.append(output / rel)
        # 显示文字：`{rel.name}`: `{panel.height:,}` 行，`{panel['symbol'].n_unique()}` 个代码，截至 `{panel['timestamp'].max()}`
        print(
            f"    {rel.name}: {panel.height:,} rows, {panel['symbol'].n_unique()} symbols, "
            f"through {panel['timestamp'].max()}"
        )
    return written


# --- 外汇 -----------------------------------------------------------------------
#
# 各个维度都不做缩减：测试数据完整保留生产数据中 20 个货币对在两种频率下的面板，
# 两种频率的行数都与生产数据完全一致。这里固定了面板的范围，
# 不衡量任何缩减效果。仍在这里逐一列出货币对，因为“生产数据里有什么就取什么”
# 和“取这二十个货币对”表达的是不同的要求，
# 只有后一项要求才可能在生产数据变化时触发检查失败。
#
# 时间戳的存储方式不同：测试数据使用带 UTC 时区的微秒级时间戳，
# 生产数据的日频面板使用 Date，4h 面板使用不带时区的毫秒级 Datetime。
# `case_studies/fx_pairs` 需要连接这两种频率的数据，
# 因此必须统一时间戳的表示方式。

FX_DIR = Path("fx") / "market"
FX_4H = FX_DIR / "4h.parquet"
FX_DAILY = FX_DIR / "daily.parquet"
FX_PAIRS = (
    "AUD_JPY",
    "AUD_NZD",
    "AUD_USD",
    "CAD_JPY",
    "CHF_JPY",
    "EUR_AUD",
    "EUR_CAD",
    "EUR_CHF",
    "EUR_GBP",
    "EUR_JPY",
    "EUR_USD",
    "GBP_AUD",
    "GBP_CHF",
    "GBP_JPY",
    "GBP_USD",
    "NZD_JPY",
    "NZD_USD",
    "USD_CAD",
    "USD_CHF",
    "USD_JPY",
)


def build_fx(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 写出 ``FX_PAIRS`` 的 4h 和日频外汇面板，时间戳带 UTC 时区。
    """Write the 4h and daily FX panels for ``FX_PAIRS`` with UTC-aware timestamps."""
    keep = list(FX_PAIRS)
    written: list[Path] = []
    (output / FX_DIR).mkdir(parents=True, exist_ok=True)

    for rel in (FX_4H, FX_DAILY):
        panel = (
            pl.scan_parquet(source / rel)
            .filter(pl.col("symbol").is_in(keep))
            .with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
            .collect()
        )
        missing = sorted(set(keep) - set(panel["symbol"].unique().to_list()))
        if missing:
            raise ValueError(f"{rel}: production carries no rows for {missing}")
        panel.write_parquet(output / rel)
        written.append(output / rel)
        # 显示文字：`{rel.name}`：`{panel.height:,}` 行，`{panel['symbol'].n_unique()}` 个货币对
        print(f"    {rel.name}: {panel.height:,} rows, {panel['symbol'].n_unique()} pairs")
    return written


# --- 美国股票 --------------------------------------------------------------
#
# 从生产数据的 3,199 个股票代码中选取 56 个，覆盖面板的整个 1962-2018 年时段。
# 当初的筛选规则没有保留下来，因此以这份名单为准。
# 这不是流动性排名：LBAI、MNTX、OCFC、PEBO 和 RDNT 与 AAPL
# 和 MSFT 都在其中，因此样本涵盖不同市值的股票，并非仅取大市值股票。

US_EQUITIES = Path("equities") / "market" / "us_equities" / "us_equities.parquet"
US_EQUITIES_TICKERS = (
    "AAL",
    "AAPL",
    "AIG",
    "AMAT",
    "AMD",
    "BAC",
    "BRCD",
    "BRCM",
    "C",
    "CAR",
    "CHK",
    "CSCO",
    "DAL",
    "DELL",
    "EBAY",
    "EMC",
    "ETFC",
    "F",
    "FB",
    "FCX",
    "FOXA",
    "GE",
    "GM",
    "GOOGL",
    "GRPN",
    "HPE",
    "INTC",
    "JDSU",
    "JNPR",
    "JPM",
    "KMI",
    "LBAI",
    "LVLT",
    "LVS",
    "MNTX",
    "MS",
    "MSFT",
    "MSI",
    "MU",
    "NVDA",
    "OCFC",
    "ORCL",
    "PEBO",
    "PFE",
    "PYPL",
    "QCOM",
    "RDNT",
    "S",
    "SIRI",
    "T",
    "TWTR",
    "TWX",
    "TYC",
    "WFC",
    "YHOO",
    "ZNGA",
)


def build_us_equities(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 写出仅保留 ``US_EQUITIES_TICKERS`` 所列股票的美国股票面板。
    """Write the US equities panel reduced to ``US_EQUITIES_TICKERS``."""
    keep = list(US_EQUITIES_TICKERS)
    (output / US_EQUITIES.parent).mkdir(parents=True, exist_ok=True)
    panel = pl.scan_parquet(source / US_EQUITIES).filter(pl.col("ticker").is_in(keep)).collect()
    missing = sorted(set(keep) - set(panel["ticker"].unique().to_list()))
    if missing:
        raise ValueError(f"{US_EQUITIES}: production carries no rows for {missing}")
    panel.write_parquet(output / US_EQUITIES)
    # 显示文字：us_equities：`{panel.height:,}` 行，`{panel['ticker'].n_unique()}` 个股票代码，`{panel['date'].min().date()}` 至 `{panel['date'].max().date()}`
    print(
        f"    us_equities: {panel.height:,} rows, {panel['ticker'].n_unique()} tickers, "
        f"{panel['date'].min().date()} to {panel['date'].max().date()}"
    )
    return [output / US_EQUITIES]


# --- FNSPID 新闻 --------------------------------------------------------------
#
# 唯一读取该数据集的笔记本 `10_text_feature_engineering/
# 07_news_return_signals` 将新闻标题与 us_equities 的前瞻收益率连接，因此
# 样本必须落在价格面板的时间窗口内，否则连接结果为空。
# 日期上限取自 `build_us_equities` 写出的面板，没有硬编码，
# 因为 WIKI/Quandl 数据的截止日期由该数据集本身决定。
#
# 原先的测试数据包含 2020-2023 年的 209 条合成新闻标题，全部晚于该截止日期。
# 07 用 109 行特征数据做连接，却没有一个交易日期能匹配，
# 于是写出了空的 `news_features.parquet`，并以状态码 0 退出。
#
# 原样保留生产数据的列名。笔记本按名称识别文本、日期和股票代码列，
# 并通过设定优先级来跳过
# `Textrank_summary`。如果整理了测试数据的列名，CI 就无法检验
# 本应测试的列识别逻辑。生产数据中的 `Author`、`Article` 和四个摘要列
# 均为空值，出于同样的原因，这里也保留空值。

FNSPID_NEWS = Path("alternative") / "news" / "fnspid" / "fnspid_test.parquet"
FNSPID_SOURCE = Path("alternative") / "news" / "fnspid" / "fnspid_1000k.parquet"

# 起始日期取决于横截面覆盖情况，而非日历。07 每天计算秩 IC，
# 并跳过股票不足十只的日期。如果只设日期上限，这 28 只股票共涉及 30,649 条新闻标题，
# 在覆盖的 2,581 天中仅有 228 天达到十只股票的门槛。
# 随着覆盖面扩大，这些日期主要集中在最后两年。将起始日期设为
# 2017-01-01，可用 5,599 条标题保留这 228 天中的 93 天，即用 18% 的文本量
# 保留 41% 的可用横截面。笔记本在内核的单个线程上对每条标题运行两遍 Transformer，
# 因此这一取舍节省的是需要处理的文本量。
FNSPID_START = date(2017, 1, 1)

# US_EQUITIES_TICKERS 中有 28 只股票在这个窗口内有生产数据下载的新闻。
# 其余 28 只股票缺少新闻有三种不同原因，都不是这里的缺陷。
# 生产文件截取了 HuggingFace 数据集的前 1,000,000 行，
# 实际按股票代码顺序存储，截到 P 开头的代码中的 PG 为止，因此排在它后面的
# 12 个代码（PYPL、QCOM、RDNT、S、SIRI、T、TWTR、TWX、TYC、WFC、YHOO、
# ZNGA）从未下载。另有五个代码排在 PG 之前，却也一行数据都没有，
# 分别是 DELL、EMC、GE、HPE、MSFT。因此，截取前缀并非全部原因，FNSPID 在这里确实没有覆盖它们。
# 剩下的 11 只股票有新闻，但都在 2017-01-01 至价格面板截止日期的窗口之外，
# 分别是 AAPL、AMD、CAR、F、FB、GM、GOOGL、INTC、JDSU、JPM、LVS。
#
# 这里显式声明股票代码，不从下载结果推导。这样，如果下载数据发生变化而丢失某些代码，
# 构建就会失败并列出缺失的代码，测试数据不会悄然缩小。
FNSPID_TICKERS = (
    "AAL",
    "AIG",
    "AMAT",
    "BAC",
    "BRCD",
    "BRCM",
    "C",
    "CHK",
    "CSCO",
    "DAL",
    "EBAY",
    "ETFC",
    "FCX",
    "FOXA",
    "GRPN",
    "JNPR",
    "KMI",
    "LBAI",
    "LVLT",
    "MNTX",
    "MS",
    "MSI",
    "MU",
    "NVDA",
    "OCFC",
    "ORCL",
    "PEBO",
    "PFE",
)


def build_fnspid(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 写出落在测试价格面板时间范围内的 FNSPID 新闻标题。
    """Write the FNSPID headlines that fall inside the fixture price panel."""
    keep = list(FNSPID_TICKERS)
    price_end = (
        pl.scan_parquet(source / US_EQUITIES)
        .filter(pl.col("ticker").is_in(list(US_EQUITIES_TICKERS)))
        .select(pl.col("date").max())
        .collect()
        .item()
    )
    (output / FNSPID_NEWS.parent).mkdir(parents=True, exist_ok=True)
    # FNSPID 按 "YYYY-MM-DD HH:MM:SS UTC" 格式存储时间戳。这里只读取日期，
    # 直接截取字符串即可避免解析一百万行后再丢弃时分秒。
    day = pl.col("Date").str.slice(0, 10).str.to_date()
    news = (
        pl.scan_parquet(source / FNSPID_SOURCE)
        .filter(pl.col("Stock_symbol").is_in(keep))
        .filter(day.is_between(pl.lit(FNSPID_START), pl.lit(price_end)))
        .sort("Date", "Stock_symbol")
        .collect()
    )
    missing = sorted(set(keep) - set(news["Stock_symbol"].unique().to_list()))
    if missing:
        raise ValueError(f"{FNSPID_SOURCE}: production carries no in-window news for {missing}")
    news.write_parquet(output / FNSPID_NEWS)
    days = news["Date"].str.slice(0, 10)
    # 显示文字：fnspid：`{news.height:,}` 条新闻标题，`{news['Stock_symbol'].n_unique()}` 个股票代码，`{days.min()}` 至 `{days.max()}`（价格面板截止于 `{price_end.date()}`）
    print(
        f"    fnspid: {news.height:,} headlines, {news['Stock_symbol'].n_unique()} tickers, "
        f"{days.min()} to {days.max()} (price panel ends {price_end.date()})"
    )
    return [output / FNSPID_NEWS]


# --- CME 期货 --------------------------------------------------------------
#
# 两部分数据有意采用不同的缩减方式。日频面板保留了生产数据中的全部
# 30 个品种：`case_studies/cme_futures/config/setup.yaml` 声明了这三十个品种，
# 并据此设置 `initial_cash` 和 `top_k_grid`。`05_evaluation` 只保留至少十个品种具有该特征的日期，
# 因此缩减后的面板无法得出任何评分。
# 只有一个笔记本 `02_financial_data_universe/
# 04_cme_futures_eda` 读取小时 K 线，而且只读取 ES。因此保留八个品种已经绰绰有余，
# 再加 22 个品种只会多占 300 MB。合约代码表将每根 K 线的工具标识符
# 映射到对应的上市合约，大小为 0.6 MB，予以完整保留，
# 这样任何品种的小时 K 线都能与相应合约关联。
#
# 数据无需转换，因此构建器直接复制文件，无需重新写入。每个文件都与生产文件
# 逐字节相同。如果用 polars 读取 Parquet 文件再写回，字节内容会变化，
# 而读者看到的数据不会有任何变化。

CME_CONTINUOUS = Path("futures") / "market" / "continuous"
CME_DAILY = CME_CONTINUOUS / "daily" / "continuous_daily.parquet"
CME_HOURLY = CME_CONTINUOUS / "hourly"
CME_SYMBOLS = CME_CONTINUOUS / "contract_symbols.parquet"
CME_HOURLY_PRODUCTS = ("6E", "CL", "ES", "GC", "NQ", "SI", "ZB", "ZN")


def build_cme_futures(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 复制日频面板、合约代码表以及 ``CME_HOURLY_PRODUCTS`` 所列品种的小时 K 线。
    """Copy the daily panel, the contract symbols and ``CME_HOURLY_PRODUCTS``' hourly bars."""
    written: list[Path] = []

    (output / CME_DAILY).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / CME_DAILY, output / CME_DAILY)
    written.append(output / CME_DAILY)
    shutil.copy2(source / CME_SYMBOLS, output / CME_SYMBOLS)
    written.append(output / CME_SYMBOLS)
    daily = pl.scan_parquet(output / CME_DAILY).select("product").collect()
    # 显示文字：continuous_daily：`{daily.height:,}` 行，`{daily['product'].n_unique()}` 个品种
    print(f"    continuous_daily: {daily.height:,} rows, {daily['product'].n_unique()} products")

    for product in CME_HOURLY_PRODUCTS:
        src_dir = source / CME_HOURLY / f"product={product}"
        if not src_dir.is_dir():
            raise FileNotFoundError(f"production carries no hourly bars for {product}: {src_dir}")
        parts = sorted(src_dir.glob("year=*/data.parquet"))
        if not parts:
            raise FileNotFoundError(f"no year partitions under {src_dir}")
        for part in parts:
            dst = output / CME_HOURLY / f"product={product}" / part.parent.name / part.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(part, dst)
            written.append(dst)
        # 显示文字：小时数据 product=`{product}`：`{len(parts)}` 个年度分区
        print(f"    hourly product={product}: {len(parts)} year partitions")
    return written


# --- CFTC 交易商持仓报告 -----------------------------------------------
#
# 整个目录只有 1.2 MB，数据也无需转换，因此构建器直接复制文件。
# 每个测试数据文件都与生产文件逐字节相同。如果用 polars 读取 Parquet 文件再写回，
# 字节内容会变化，而读者看到的数据不会有任何变化。
#
# 生产数据里有哪些品种就复制哪些，不按预先声明的清单筛选，
# 因为 `data/futures/loader.py::list_cot_products` 通过枚举此目录返回品种列表。
# 如果测试数据只保留部分品种，加载器在 CI 中返回的品种列表就会与
# 读者得到的列表不同。这里声明的是必须具备的最低集合，即
# `04_fundamental_alternative_data/08_futures_positioning`
# 按名称加载的品种。因此，只要生产目录缺少其中一个品种，构建就会在这里失败，
# 避免交付笔记本无法读取的测试数据。

COT_DIR = Path("futures") / "positioning" / "cot"
COT_REQUIRED_PRODUCTS = ("CL", "ES", "GC")


def build_cot(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中各品种的所有 COT Parquet 文件。
    """Copy every per-product COT parquet production carries, verbatim."""
    source_dir = source / COT_DIR
    products = sorted(p.stem for p in source_dir.glob("*.parquet"))
    if missing := sorted(set(COT_REQUIRED_PRODUCTS) - set(products)):
        raise FileNotFoundError(
            f"Production carries no COT reports for {missing} at {source_dir}. "
            "08_futures_positioning loads those products by name. Fetch them with "
            f"data/futures/positioning/cot_download.py --products {','.join(missing)}."
        )

    written: list[Path] = []
    rows = 0
    for product in products:
        destination = output / COT_DIR / f"{product}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / f"{product}.parquet", destination)
        rows += pl.scan_parquet(destination).select(pl.len()).collect().item()
        written.append(destination)
    size = sum(path.stat().st_size for path in written) / 1e6
    # 显示文字：cot/：`{len(written)}` 个品种，`{rows:,}` 行（`{size:.1f}` MB），已原样复制
    print(f"    cot/: {len(written)} products, {rows:,} rows ({size:.1f} MB), copied verbatim")
    return written


# --- SEC 申报文件、XBRL 基本面数据与 Form 4 --------------------------------
#
# 这四份测试数据共用生成程序，即 `data/equities/fundamentals/` 和
# `data/equities/positioning/form4_download.py`，并共用
# `data/equities/loader.py` 中读取这些数据的加载器。
#
# 其中三份原样复制生产数据。生产环境中的 SEC 语料库规模已经适合作为测试数据
# （sp100 参考面板中每份申报文件占一行，附有正文，XBRL 面板覆盖 20 个 CIK），
# 因此再缩减只会删掉读者原本能看到的数据行，
# 却节省不了空间。第四份是 sp500 10-Q 面板，生产数据涵盖 477 个股票代码，
# 这里仅保留测试数据中的 13 个。
#
# 这里没有声明 `equities/fundamentals/xbrl/filing_dates/`。它是
# `xbrl_download.py` 自用的 HTTP 缓存，保存 accession -> filing_date 映射，
# 只有该脚本读写它，没有加载器、笔记本或测试会打开它。因此已将其从
# 测试数据中删除，未纳入声明。

SEC_10K_REFERENCE = (
    Path("equities") / "fundamentals" / "10k" / "sp100" / "reference" / "all_10k_filings.parquet"
)
SEC_8K_REFERENCE = (
    Path("equities") / "fundamentals" / "8k" / "sp100" / "reference" / "all_8k_filings.parquet"
)
SEC_10Q_REFERENCE = (
    Path("equities") / "fundamentals" / "10q" / "sp500" / "reference" / "all_10q_filings.parquet"
)
# 测试数据中保留的 13 个股票代码。`load_sp500_10q_mda` 支持按股票代码筛选，
# 默认读取全部代码，因此读者看到的就是这份名单。
SEC_10Q_SYMBOLS = (
    "AAPL",
    "AMZN",
    "GOOG",
    "GOOGL",
    "JNJ",
    "MSFT",
    "NVDA",
    "PG",
    "TSLA",
    "UNH",
    "V",
    "WMT",
    "XOM",
)
XBRL_FUNDAMENTALS = Path("equities") / "fundamentals" / "xbrl" / "fundamentals.parquet"
FORM4_DIR = Path("equities") / "positioning" / "form4"


def _copy_verbatim(source: Path, output: Path, relative: Path, download: str) -> Path:
    # 中文说明
    # 将一个生产文件原样复制到测试数据中。
    """Copy one production file into the fixture, unchanged."""
    src = source / relative
    if not src.exists():
        raise FileNotFoundError(f"{relative} not found at {src}. Fetch it with {download}.")
    dst = output / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def build_sec_filing_references(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 完整复制 sp100 的 10-K 和 8-K 面板，将 sp500 的 10-Q 面板缩减至 13 个股票代码。
    """Copy the sp100 10-K and 8-K panels whole; cut the sp500 10-Q panel to 13 symbols."""
    download = "data/equities/fundamentals/filings_download.py"
    written: list[Path] = []
    for relative, form in ((SEC_10K_REFERENCE, "10-K"), (SEC_8K_REFERENCE, "8-K")):
        dst = _copy_verbatim(source, output, relative, f"{download} --form {form} --universe sp100")
        frame = pl.read_parquet(dst)
        # 显示文字：`{relative.name}`：`{frame.height:,}` 份申报文件，`{frame['symbol'].n_unique()}` 个股票代码，已原样复制
        print(
            f"    {relative.name}: {frame.height:,} filings, "
            f"{frame['symbol'].n_unique()} symbols, copied verbatim"
        )
        written.append(dst)

    src = source / SEC_10Q_REFERENCE
    if not src.exists():
        raise FileNotFoundError(
            f"{SEC_10Q_REFERENCE} not found at {src}. Fetch it with "
            f"{download} --form 10-Q --universe sp500."
        )
    frame = pl.read_parquet(src)
    missing = sorted(set(SEC_10Q_SYMBOLS) - set(frame["symbol"].unique().to_list()))
    if missing:
        raise ValueError(
            f"Production's sp500 10-Q panel carries no filings for {missing}. The fixture "
            "declares them, so a narrower panel would ship a fixture short of its own budget."
        )
    reduced = frame.filter(pl.col("symbol").is_in(SEC_10Q_SYMBOLS))
    dst = output / SEC_10Q_REFERENCE
    dst.parent.mkdir(parents=True, exist_ok=True)
    reduced.write_parquet(dst)
    # 显示文字：`{SEC_10Q_REFERENCE.name}`：保留 `{reduced.height:,}` 份申报文件（共 `{frame.height:,}` 份），涵盖 `{reduced['symbol'].n_unique()}` 个股票代码（共 `{frame['symbol'].n_unique()}` 个）
    print(
        f"    {SEC_10Q_REFERENCE.name}: {reduced.height:,} of {frame.height:,} filings, "
        f"{reduced['symbol'].n_unique()} of {frame['symbol'].n_unique()} symbols"
    )
    written.append(dst)
    return written


def build_xbrl_fundamentals(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制 XBRL 季度基本面面板。
    """Copy the XBRL quarterly fundamentals panel verbatim."""
    dst = _copy_verbatim(
        source, output, XBRL_FUNDAMENTALS, "data/equities/fundamentals/xbrl_download.py"
    )
    frame = pl.read_parquet(dst)
    # 显示文字：fundamentals.parquet：`{frame.height:,}` 行，`{frame['symbol'].n_unique()}` 个股票代码，已原样复制
    print(
        f"    fundamentals.parquet: {frame.height:,} rows, {frame['symbol'].n_unique()} symbols, "
        "copied verbatim"
    )
    return [dst]


def build_form4(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中的所有 Form 4 XML 文件。
    #
    # `04_fundamental_alternative_data/03_sec_form4_insider_transactions` 枚举
    # 各个股票代码目录，并不指定某个目录，因此生产数据里有哪些文件，测试数据就包含哪些。
    # 如果一份文件都没有，则抛出异常。
    """Copy every Form 4 XML production carries, verbatim.

    `04_fundamental_alternative_data/03_sec_form4_insider_transactions` enumerates
    the ticker directories rather than naming one, so the fixture is whatever
    production holds; it raises if that is nothing.
    """
    source_dir = source / FORM4_DIR
    filings = sorted(source_dir.rglob("*.xml")) if source_dir.is_dir() else []
    if not filings:
        raise FileNotFoundError(
            f"No Form 4 filings under {source_dir}. Fetch them with "
            "data/equities/positioning/form4_download.py --ticker TSLA --count 20."
        )
    written: list[Path] = []
    for filing in filings:
        dst = output / FORM4_DIR / filing.relative_to(source_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(filing, dst)
        written.append(dst)
    tickers = sorted({filing.relative_to(source_dir).parts[0] for filing in filings})
    # 显示文字：form4/：`{len(written)}` 份申报文件，涉及 `{', '.join(tickers)}`，已原样复制
    print(f"    form4/: {len(written)} filings for {', '.join(tickers)}, copied verbatim")
    return written


# --- NASDAQ ITCH 消息与 ES 单个期货合约 ---------------------
#
# 这四个测试数据文件所在的路径原本由 `tests/generate_test_microstructure.py`
# 填入合成数据。后来分两次用生产数据扩充了这些文件：
# 2026-05-06 扩充 ES，以满足 `timestamp`/`tenor`/`product` 模式要求；2026-05-17
# 扩充 ITCH 的 `A`、`P`、`R` 消息，使 08_financial_features/02_microstructure_features 能够运行。
# 生成器当时没有同步更新，因此一连四个月，两个生成程序向相同的路径写入不同内容，
# 最终内容取决于哪个程序最后运行。现在生成器将这些文件列入
# `PRODUCTION_SOURCED` 集合，拒绝生成它们，改在这里声明。

ITCH_MESSAGES = Path("equities") / "market" / "microstructure" / "nasdaq_itch" / "messages"
# 测试数据中保留的五个股票代码。增加代码的成本很低，但
# 02_microstructure_features 要求 AAPL 成交记录数 >= 100，并按名称读取其中三个代码，
# 因此缩减名单才会导致失败。
ITCH_SYMBOLS = ("AAPL", "GOOGL", "MSFT", "NVDA", "TSLA")
ITCH_ROWS_PER_SYMBOL = 500
# `R` 是股票目录，每个股票代码占一行，因此全部保留，不设行数上限。
# `A` 和 `P` 是笔记本读取的消息类型。
ITCH_MESSAGE_TYPES = ("A", "P", "R")

ES_INDIVIDUAL = Path("futures") / "market" / "individual" / "ES" / "data.parquet"


def build_nasdaq_itch_messages(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 从生产数据中取每个股票代码的前 ``ITCH_ROWS_PER_SYMBOL`` 条消息。
    #
    # 生产数据按时间戳顺序将每种消息存为 43 个 Parquet 分片。
    # 抽取时按该顺序读取各分片，保留每个股票代码最前面的消息，再按时间戳
    # 重新排序。这样得到的是交易日开始时的一段连续记录，而非散布在全天的样本。
    # 读取限价订单簿需要用到事件发生前的新增委托消息，
    # 而随机抽样无法为买卖任一侧提供完整记录。
    #
    # `R` 中每个股票代码占一行，全部保留。
    """Take the first ``ITCH_ROWS_PER_SYMBOL`` messages per symbol from production.

    Production stores each message type as 43 parquet parts in timestamp order. The
    reduction reads them in that order, keeps the head per symbol, and re-sorts by
    timestamp, which is what makes the result a contiguous early slice of the
    trading day rather than a sample scattered across it: a limit-order-book reader
    needs the adds that precede an event, and a random sample supplies neither side.

    `R` has one row per symbol and is taken whole.
    """
    written: list[Path] = []
    for message_type in ITCH_MESSAGE_TYPES:
        source_dir = source / ITCH_MESSAGES / message_type
        parts = sorted(source_dir.glob("part-*.parquet"))
        if not parts:
            raise FileNotFoundError(
                f"No ITCH {message_type} messages at {source_dir}. Parse them with "
                "data/equities/market/microstructure/nasdaq_itch_download.py."
            )
        frame = pl.scan_parquet(parts).filter(pl.col("stock").is_in(ITCH_SYMBOLS)).collect()
        missing = sorted(set(ITCH_SYMBOLS) - set(frame["stock"].unique().to_list()))
        if missing:
            raise ValueError(
                f"Production ITCH {message_type} carries no messages for {missing}. "
                "The fixture's consumers read those symbols by name."
            )
        columns = frame.columns
        if message_type != "R":
            frame = (
                frame.group_by("stock", maintain_order=True)
                .head(ITCH_ROWS_PER_SYMBOL)
                .select(columns)
                .sort("timestamp")
            )
        destination = output / ITCH_MESSAGES / message_type / "part-000000.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(destination)
        # 显示文字：`{message_type}`/：`{frame.height:,}` 行，`{frame['stock'].n_unique()}` 个股票代码
        print(f"    {message_type}/: {frame.height:,} rows, {frame['stock'].n_unique()} symbols")
        written.append(destination)
    return written


def build_individual_futures_es(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中 ES 各个期货合约的 K 线。
    #
    # 十年间所有挂牌合约月份的数据共占 290 KB。要缩减数据就得选择保留哪些月份，
    # 而读取该文件的笔记本演示的正是如何在这些月份的合约之间移仓，
    # 因此删去任何一个月份都会删掉演示所需的数据。
    #
    # 该文件旁的 CL 和 NQ 文件均为合成数据，由
    # `tests/generate_test_microstructure.py` 生成，生产数据中两者都没有。
    """Copy the production ES individual-contract bars verbatim.

    290 KB for ten years across every listed contract month. A reduction would have
    to choose which months to keep, and the notebook that reads this file rolls
    between them, so dropping any is dropping the thing it demonstrates.

    CL and NQ sit beside this file and are synthetic, from
    `tests/generate_test_microstructure.py`; production carries neither.
    """
    src = source / ES_INDIVIDUAL
    if not src.exists():
        raise FileNotFoundError(
            f"ES individual contracts not found at {src}. Fetch them with "
            "data/futures/market/cme_download.py."
        )
    dst = output / ES_INDIVIDUAL
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
    print(
        f"    ES/data.parquet: {rows:,} rows ({dst.stat().st_size / 1e6:.1f} MB), copied verbatim"
    )
    return [dst]


# --- 已发布的因子收益率、FRED 宏观数据与链上 TVL ---------------------
#
# 这四个数据源均直接下载，无需推导，合计约 9 MB，而测试数据共占
# 529 MB，因此四个构建器都直接复制文件。每个测试数据文件都与生产文件
# 逐字节相同。如果用 polars 读取 Parquet 文件再写回，字节内容会变化，
# 而读者看到的数据不会有任何变化。
#
# 每个构建器都复制生产数据中该来源的全部文件，只声明最低要求，
# 即加载器可按名称指定的文件或笔记本按路径打开的文件。
# 如果生产目录缺少其中任何一个文件，构建就会在此失败，以免交付
# 笔记本无法读取的测试数据。如果生产目录增加了文件，也会一并交付，
# 不会悄然遗漏。
#
# 这里接替的并非规模较小的构建器。此前根本没有构建器：测试数据仓库中的
# 51 个文件全部缺少生成程序，因此既没有程序能从生产数据重新生成它们，
# 也没有说明它们应包含什么。行数差异表明这些数据已偏离生产数据。
# 测试数据中的每个 AQR Parquet 文件都比生产文件少 2 至 64 行，
# 这是快照过时的表现。FRED 面板则同时出现了两个方向的偏差：
# `fred_macro_initial_release` 比生产数据多 49 行，
# `fred_macro_raw` 则少 27,132 行。

FF_DIR = Path("factors") / "fama-french"
AQR_DIR = Path("factors") / "aqr"
MACRO_DIR = Path("macro")
ONCHAIN_DIR = Path("crypto") / "onchain"

# `data/factors/loader.py::load_ff_factors` 可按名称指定的六个文件。它的两个 Literal
# 参数决定了所有可访问的组合，因此可直接从函数签名读出，无需单独维护：
# dataset in (ff3, ff5, mom) x frequency in (daily, monthly)。测试数据中的
# 另外四个文件，即 bp_me、ind_5、port_size、ff3_developed，
# 只能直接按路径打开，有则复制，不要求必须存在。
FF_REQUIRED = tuple(
    f"{dataset}_{frequency}.parquet"
    for dataset in ("ff3", "ff5", "mom")
    for frequency in ("daily", "monthly")
)

# 包括 `load_aqr_factors` 按名称映射的四个文件，以及 01_process_is_edge/
# factor_regimes 和 17_portfolio_construction/05_factor_allocation_evidence 按路径
# 打开的两个文件。其余文件有则复制，不要求必须存在。
AQR_REQUIRED = (
    "qmj_factors.parquet",
    "bab_factors.parquet",
    "hml_devil.parquet",
    "vme_factors.parquet",
    "century_premia.parquet",
    "tsmom.parquet",
)

# `fred_macro.parquet` 是三个教学笔记本按路径读取的已对齐面板。
# 原始数据文件和元数据文件则是 `data/macro/loader.py` 在输出中指明的文件。
#
# 这里列入 `fred_macro_initial_release.parquet`，因为它来自另一个下载脚本，
# 即 `download_alfred.py` 而非 `download.py`。因此，生产目录树可能拥有这里的
# 所有其他文件，唯独缺少这一个。`04_fundamental_alternative_data/
# 07_macro_data_alignment` 无条件调用 `load_macro_initial_release()`。如果缺少该文件，
# 构建原本可以成功，但笔记本会抛出异常。另外三个文件并非必需，
# 即两份字典和 `initial_release_raw`。复制它们是因为生产数据中有这些文件，
# 本仓库没有任何程序读取它们。
MACRO_REQUIRED = (
    "fred_macro.parquet",
    "fred_macro_raw.parquet",
    "fred_macro_metadata.parquet",
    "fred_macro_initial_release.parquet",
)

# 04_fundamental_alternative_data 将链名代入 f 字符串，读取各条链的文件，
# 因此这四条链都是读取逻辑所必需的，不能任选。
ONCHAIN_REQUIRED = (
    "defillama_tvl_total.parquet",
    "defillama_tvl_arbitrum.parquet",
    "defillama_tvl_bsc.parquet",
    "defillama_tvl_ethereum.parquet",
    "defillama_tvl_solana.parquet",
    "coingecko_ethereum.parquet",
)


def _copy_flat_directory(
    source: Path,
    output: Path,
    directory: Path,
    required: tuple[str, ...],
    patterns: tuple[str, ...],
    label: str,
    fetch_hint: str,
) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中某个下载来源的文件，并检查必需文件是否齐全。
    #
    # 参数：
    #     source: 生产数据根目录。
    #     output: 测试数据根目录。
    #     directory: 两个根目录下用于存放该来源文件的相对路径。
    #     required: 加载器可按名称指定或笔记本按路径打开的文件名。
    #         如果生产目录缺少其中任何一个文件，构建就会失败，
    #         以免交付无法满足读取要求的测试数据。
    #     patterns: 匹配该来源文件的通配模式。这里有意不用 ``*``，
    #         因为 AQR 目录还包含 ``source/`` 子目录树，其中的 15 份原始
    #         电子表格共占 95 MB，没有加载器会读取它们。
    #     label: 构建摘要中打印的名称。
    #     fetch_hint: 缺少必需文件时应运行的命令。
    #
    # 返回值：
    #     已写入的测试数据文件路径。
    #
    # 异常：
    #     FileNotFoundError: 生产数据中没有该来源的任何文件，或缺少
    #         必需文件时抛出。
    """Copy production's files for one downloaded source, verbatim, and check the minimum.

    Args:
        source: Production data root.
        output: Fixture data root.
        directory: Path under both roots holding this source's files.
        required: File names a loader can name or a notebook opens by path. A
            production directory missing one of these fails rather than shipping a
            fixture that cannot satisfy it.
        patterns: Globs naming what belongs to this source. Deliberately not ``*``:
            the AQR directory also holds a ``source/`` tree of the original 15
            spreadsheets, 95 MB that no loader reads.
        label: Printed name for the build summary.
        fetch_hint: What to run when a required file is missing.

    Returns:
        The fixture paths written.

    Raises:
        FileNotFoundError: If production carries none of this source, or is missing a
            required file.
    """
    source_dir = source / directory
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Production carries no {label} at {source_dir}. {fetch_hint}")

    names = sorted({path.name for pattern in patterns for path in source_dir.glob(pattern)})
    if missing := sorted(set(required) - set(names)):
        raise FileNotFoundError(
            f"Production is missing {label} files {missing} at {source_dir}. {fetch_hint}"
        )

    written: list[Path] = []
    for name in names:
        destination = output / directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / name, destination)
        written.append(destination)
    size = sum(path.stat().st_size for path in written) / 1e6
    # 显示文字：`{label}`：`{len(written)}` 个文件（`{size:.1f}` MB），已原样复制
    print(f"    {label}: {len(written)} files ({size:.1f} MB), copied verbatim")
    return written


def build_fama_french_factors(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中的所有 Fama-French 因子 Parquet 文件。
    """Copy every Fama-French factor parquet production carries, verbatim."""
    return _copy_flat_directory(
        source,
        output,
        FF_DIR,
        FF_REQUIRED,
        ("*.parquet",),
        "fama-french/",
        "Fetch them with data/factors/ff_download.py.",
    )


def build_aqr_factors(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制 AQR 发布的因子 Parquet 文件及其元数据。
    #
    # 不复制同目录下的 ``source/`` 子目录树，其中的 15 份原始电子表格是这些
    # Parquet 文件的转换来源，共占 95 MB，没有加载器会打开它们。
    """Copy AQR's published factor parquets and their metadata, verbatim.

    Not the ``source/`` tree beside them: those are the 15 original spreadsheets the
    parquets were converted from, 95 MB that no loader opens.
    """
    return _copy_flat_directory(
        source,
        output,
        AQR_DIR,
        AQR_REQUIRED,
        ("*.parquet", "metadata.json"),
        "aqr/",
        "Fetch them with data/factors/aqr_download.py.",
    )


def build_fred_macro(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中的 FRED 宏观面板。
    #
    # 只复制 ``fred_macro*`` 文件。生产目录还包含下载脚本、
    # 一个加载器、一份 README 和两个描述数据概况的 JSON 文件，笔记本都不会通过
    # ``ML4T_DATA_PATH`` 读取它们。
    """Copy the FRED macro panels production carries, verbatim.

    Only the ``fred_macro*`` files. The production directory also holds the download
    scripts, a loader, a README and two profile JSONs, none of which a notebook reads
    through ``ML4T_DATA_PATH``.
    """
    return _copy_flat_directory(
        source,
        output,
        MACRO_DIR,
        MACRO_REQUIRED,
        ("fred_macro*.parquet",),
        "macro/",
        "Fetch them with data/macro/download.py and data/macro/download_alfred.py.",
    )


def build_crypto_onchain(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制 DefiLlama TVL 序列和 CoinGecko 链上序列。
    """Copy the DefiLlama TVL and CoinGecko on-chain series, verbatim."""
    return _copy_flat_directory(
        source,
        output,
        ONCHAIN_DIR,
        ONCHAIN_REQUIRED,
        ("*.parquet",),
        "onchain/",
        "Fetch them with data/crypto/onchain/download.py.",
    )


# --- 标普 500 期权探索性数据分析 ------------------------------------------------------
#
# 该数据集独立于上面的 `sp500_options`，位于 `sp500/options_eda/`，由
# `load_sp500_options_eda` 读取。共有四个笔记本使用它：02/07 分析期权链结构、
# 波动率微笑和隐含波动率曲面，02/08 分析 AAPL 在 2020 年的期权希腊字母指标，02/09 构建
# AAPL 在 2019 年的固定期限跨式组合序列，08/03 则计算全部八个标的资产的
# 跨工具特征。
#
# 下面的抽样范围取自这些笔记本自身声明的参数，因为原测试数据的覆盖范围
# 比各个笔记本要求的都窄，却没有任何提示。
# 原测试数据的期权价值度只有 0.95-1.05，剩余期限也不超过 45 天，而
# 02/07 声明的范围如下：
#
# CHAIN_BAND = (0.7, 1.3)   波动率微笑的形状       - 测试数据仅覆盖 0.95-1.05
# SPREAD_BAND = (0.5, 1.5)  "本节研究的是两翼的价差表现"
# WING_BAND = (0.9, 1.1)    区分接近平值与远离平值的期权
# SURFACE_MAX_DAYS = 180    在单独一节中绘制远期到期合约的波动率曲面
#
# 结果，波动率微笑曲线看不出微笑，两翼分析没有两翼数据，“远离平值”的区间
# 为空，远期到期合约一节画不出任何内容。但笔记本每次都能通过测试，
# 因为这些小节遇到空数据框时只会显示空结果，
# 不会抛出异常。股票代码列表也有同样不易察觉的错误：测试数据包含
# AMD、GOOG 和 INTC，却缺少 BA、JPM、KO 和 XOM，因此
# `08_financial_features/03_structural_cross_instrument_features` 在第
# 73 行指定的八个股票代码中，有四个返回空结果。
#
# 仍在以下两个维度上缩减数据。选择这两个维度，是为了让每个已声明的参数
# 都能在数据中找到相应的观测：
#
# - 剔除 CHAIN_BAND 之外的合约。这会截短原本延伸至
# (0.5, 1.5) 的 SPREAD_BAND。该节仍保留 WING_BAND 两侧实际的翼部数据，
# 足以开展翼部分析，同时剔除两翼深处的报价，那里报价陈旧，
# 却占了大部分数据行。
# - 缩减最近几个到期日以外的合约。近期合约链和远期到期区间都要保留，
# 因为 02/07 分别绘制两者。只取“最近 N 个到期日”会让远期区间无数据可用：
# 即使是第六近的到期日，剩余期限也从不超过
# 120 天。
#
# 始终保留全部交易日。02/09 在每个交易日从剩余期限为 25-35 天的合约中选取一个跨式组合，
# 据此构建日频序列，因此如果按固定步长抽取交易日，
# 就会使该笔记本研究的序列变得稀疏。

SP500_OPTIONS_EDA_DIR = SP500_DIR / "options_eda"
SP500_OPTIONS_EDA_YEARS = (2019, 2020)
SP500_OPTIONS_EDA_SYMBOLS = ("AAPL", "AMZN", "BA", "GOOGL", "JPM", "KO", "MSFT", "XOM")
# 这里列出 02/07 的 CHAIN_BAND、SURFACE_MAX_DAYS 和 WING_BAND，
# 以便抽样范围与笔记本同步更新。
SP500_OPTIONS_EDA_BAND = (0.7, 1.3)
SP500_OPTIONS_EDA_FAR_DAYS = 180
SP500_OPTIONS_EDA_WING_BAND = (0.9, 1.1)
SP500_OPTIONS_EDA_NEAR_EXPIRATIONS = 6
SP500_OPTIONS_EDA_FAR_EXPIRATIONS = 2
# 02/09 的 DTE_WINDOW，以及演示所用的股票代码和年份。这里用断言验证这些条件，
# 因为数据按到期日缩减。这样的抽样限制恰好可能让该笔记本选不到合约，
# 即便其他所有使用这些数据的程序
# 看起来仍然运行正常。
SP500_OPTIONS_EDA_DTE_WINDOW = (25, 35)
SP500_OPTIONS_EDA_DEMO = ("AAPL", 2019)


def build_sp500_options_eda(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 按期权价值度和到期日缩减生产期权链，始终保留全部交易日。
    #
    # 删除生产数据中的 ``year`` 列。``load_sp500_options_eda``
    # 使用 ``hive_partitioning=True`` 扫描 ``year=*.parquet``，因此分区键
    # 取自路径。如果文件中保留同名列，分区键就会有
    # 第二个来源。
    """Reduce the production chains on moneyness and expiration, never on session.

    The ``year`` column production carries is dropped. ``load_sp500_options_eda``
    scans ``year=*.parquet`` with ``hive_partitioning=True``, so the partition key
    comes from the path; a column of the same name in the file is a second source
    for it.
    """
    out_dir = output / SP500_OPTIONS_EDA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = list(SP500_OPTIONS_EDA_SYMBOLS)
    low, high = SP500_OPTIONS_EDA_BAND
    written: list[Path] = []

    for year in SP500_OPTIONS_EDA_YEARS:
        src = source / SP500_OPTIONS_EDA_DIR / f"year={year}.parquet"
        if not src.exists():
            raise FileNotFoundError(
                f"{src} not found. Build it with data/equities/market/sp500/build_options_eda.py."
            )
        full = pl.scan_parquet(src).filter(pl.col("symbol").is_in(keep))
        if absent := sorted(
            set(keep) - set(full.select("symbol").unique().collect()["symbol"].to_list())
        ):
            raise ValueError(
                f"Production's {year} chain carries no rows for {absent}. The fixture "
                "declares all eight underlyings and a chapter-8 notebook asks for them "
                "by name, so a narrower source would reintroduce the gap this builder "
                "exists to close."
            )
        banded = full.filter((pl.col("strike") / pl.col("underlying_price")).is_between(low, high))

        def _nearest(frame: pl.LazyFrame, keep_ranks: int) -> pl.LazyFrame:
            return (
                frame.with_columns(
                    pl.col("expiration").rank("dense").over("symbol", "date").alias("_rank")
                )
                .filter(pl.col("_rank") <= keep_ranks)
                .drop("_rank")
            )

        near = _nearest(
            banded.filter(pl.col("days_to_maturity") <= SP500_OPTIONS_EDA_FAR_DAYS),
            SP500_OPTIONS_EDA_NEAR_EXPIRATIONS,
        )
        far = _nearest(
            banded.filter(pl.col("days_to_maturity") > SP500_OPTIONS_EDA_FAR_DAYS),
            SP500_OPTIONS_EDA_FAR_EXPIRATIONS,
        )
        reduced = (
            pl.concat([near, far])
            .collect()
            .drop("year", strict=False)
            .sort("date", "symbol", "expiration", "call_put", "strike")
        )
        _require_every_declared_band_reaches_data(reduced, year)
        written.append(_write_options_eda_part(reduced, out_dir, year))

    _require_constant_maturity_window(out_dir)
    return written


def _write_options_eda_part(frame: pl.DataFrame, out_dir: Path, year: int) -> Path:
    dst = out_dir / f"year={year}.parquet"
    frame.write_parquet(dst)
    # 显示文字：year=`{year}`：`{frame.height:,}` 行，`{frame['symbol'].n_unique()}` 个股票代码，`{frame['date'].n_unique()}` 个交易日，`{frame['expiration'].n_unique()}` 个到期日（`{dst.stat().st_size / 1000000.0:.1f}` MB）
    print(
        f"    year={year}: {frame.height:,} rows, {frame['symbol'].n_unique()} symbols, "
        f"{frame['date'].n_unique()} sessions, {frame['expiration'].n_unique()} expirations "
        f"({dst.stat().st_size / 1e6:.1f} MB)"
    )
    return dst


def _require_every_declared_band_reaches_data(frame: pl.DataFrame, year: int) -> None:
    # 中文说明
    # 02/07 声明的每个区间两侧都必须有数据行。
    #
    # 原先的测试数据无法通过这项检查。无论区间完全落在数据范围之内，
    # 还是完全落在范围之外，都会显示空数据框，
    # 而笔记本在这两种情况下都会报告运行成功。
    """Each of 02/07's declared bands has to have rows on both of its sides.

    This is the check the previous fixture would have failed. A band that lands
    entirely inside the data, or entirely outside it, renders an empty frame and
    the notebook reports a clean run either way.
    """
    moneyness = frame["strike"] / frame["underlying_price"]
    wing_low, wing_high = SP500_OPTIONS_EDA_WING_BAND
    checks = {
        f"below the {wing_low} wing": int((moneyness < wing_low).sum()),
        f"above the {wing_high} wing": int((moneyness > wing_high).sum()),
        f"beyond {SP500_OPTIONS_EDA_FAR_DAYS} days to maturity": int(
            (frame["days_to_maturity"] > SP500_OPTIONS_EDA_FAR_DAYS).sum()
        ),
    }
    if empty := sorted(name for name, count in checks.items() if not count):
        raise ValueError(
            f"{year}: the reduction leaves nothing {' or '.join(empty)}. "
            "02_financial_data_universe/07_sp500_options_eda declares WING_BAND and "
            "SURFACE_MAX_DAYS to separate those regions, and a section with nothing on "
            "one side of its own boundary renders empty rather than failing."
        )
    # 显示文字：数据已覆盖的声明区间：
    print(
        "      declared bands reached: "
        + ", ".join(f"{name} {count:,}" for name, count in checks.items())
    )


def _require_constant_maturity_window(out_dir: Path) -> None:
    # 中文说明
    # 02/09 演示中的每个交易日都必须有合约落在其剩余到期天数窗口内。
    #
    # 笔记本每天选取剩余期限最接近 30 天、看涨期权 Delta 的绝对值最接近 0.50（市场惯称“50 Delta”）的跨式组合，
    # 以此构建日频序列。如果限制保留的到期日后，某些交易日在
    # 25-35 天窗口内没有合约，笔记本也不会报错，只会悄然缩短
    # 整个笔记本所研究的序列。
    """Every session of the 02/09 demo must offer a contract inside its DTE window.

    The notebook builds a daily series by picking, each day, the straddle closest to
    30 days and 50 delta. An expiration cap that leaves some sessions with nothing
    in the 25-35 day window does not fail the notebook - it silently shortens the
    series the whole notebook is about.
    """
    symbol, year = SP500_OPTIONS_EDA_DEMO
    low, high = SP500_OPTIONS_EDA_DTE_WINDOW
    frame = pl.read_parquet(out_dir / f"year={year}.parquet").filter(pl.col("symbol") == symbol)
    in_window = frame.filter(pl.col("days_to_maturity").is_between(low, high))
    sessions = frame["date"].n_unique()
    missing = sessions - in_window["date"].n_unique()
    if missing:
        raise ValueError(
            f"{missing} of {sessions} {symbol} {year} sessions carry no contract with "
            f"{low}-{high} days to maturity, which is the window "
            "02_financial_data_universe/09_options_continuous selects in."
        )
    # 显示文字：`{symbol}` `{year}`：全部 `{sessions}` 个交易日均有剩余期限为 `{low}`-`{high}` 天的合约
    print(f"    {symbol} {year}: all {sessions} sessions offer a {low}-{high} DTE contract")


# --- 13F 批量持仓数据 --------------------------------------------------------
#
# 这是覆盖全部申报机构的季度归档，与上方精选的十家机构面板不同。
# `04_fundamental_alternative_data/10_institutional_holdings_13f`
# 读取一个季度的数据，并按申报持仓价值对管理人排名。因此，缩减数据时必须
# 完整保留入选申报文件的全部持仓行，保留的管理人数量也必须多于笔记本列入排名的数量。
#
# 600 并非新设的数量：从生产数据中选取申报持仓总价值最高的 600 个 CIK，
# 即可逐行复现已有的测试数据
# （1,327,852 行、743 份申报文件、21,388 只证券）。此前没有记录这条规则，
# 这项声明只是将它明确写出。

_13F_BULK_QUARTER = "2024Q3"
_13F_BULK_MANAGERS = 600
_13F_BULK = (
    Path("equities")
    / "positioning"
    / "13f"
    / "bulk"
    / _13F_BULK_QUARTER
    / "institutional_holdings.parquet"
)
# 笔记本声明的 TOP_N 和 CO_OWNERSHIP_UNIVERSE。保留的管理人多于排名入选的管理人，
# 才能使结果反映真实排名，避免排名仅由
# 测试数据的规模决定。
_13F_BULK_NOTEBOOK_TOP_N = 500


def build_13f_bulk_holdings(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 保留申报持仓总价值最高的 600 位管理人的全部头寸。
    """Keep every position of the 600 managers reporting the most value."""
    src = source / _13F_BULK
    if not src.exists():
        raise FileNotFoundError(
            f"{_13F_BULK} not found at {src}. Fetch it with "
            f"data/equities/positioning/13f_download.py --mode bulk --quarters {_13F_BULK_QUARTER}."
        )
    full = pl.read_parquet(src)
    ranked = (
        full.group_by("cik")
        .agg(pl.col("value_thousands").sum().alias("reported_value"))
        .sort(["reported_value", "cik"], descending=[True, False])
        .head(_13F_BULK_MANAGERS)
    )
    if ranked.height < _13F_BULK_MANAGERS:
        raise ValueError(
            f"Production's {_13F_BULK_QUARTER} archive carries {ranked.height} managers, "
            f"fewer than the {_13F_BULK_MANAGERS} this fixture declares."
        )
    reduced = full.filter(pl.col("cik").is_in(ranked["cik"].implode()))

    # 笔记本有两节依赖的数据行可能被简单的前 N 名筛选丢弃，
    # 届时两节都只会显示空表，不会报错。
    repeat_filers = (
        reduced.group_by("cik")
        .agg(pl.col("accession_no").n_unique().alias("filings"))
        .filter(pl.col("filings") > 1)
    )
    if not repeat_filers.height:
        raise ValueError(
            "No manager in the reduced set filed more than once in the window, so "
            "the 'one filing per manager' section has nothing to demonstrate."
        )
    implied = (
        reduced.filter(pl.col("shares") > 0)
        .with_columns((pl.col("value_thousands") / pl.col("shares")).alias("implied_price"))
        .group_by("accession_no")
        .agg(pl.col("implied_price").median().alias("median_implied_price"))
    )
    unbelievable = implied.filter(~pl.col("median_implied_price").is_between(1.0, 10_000.0))
    if not unbelievable.height:
        raise ValueError(
            "Every filing in the reduced set implies a believable price per share, so "
            "the screening section screens nothing out."
        )

    dst = output / _13F_BULK
    dst.parent.mkdir(parents=True, exist_ok=True)
    reduced.write_parquet(dst)
    # 显示文字：`{_13F_BULK_QUARTER}`：保留 `{reduced.height:,}` 个头寸（共 `{full.height:,}` 个），涵盖 `{reduced['cik'].n_unique()}` 位管理人（共 `{full['cik'].n_unique():,}` 位，笔记本列出前 `{_13F_BULK_NOTEBOOK_TOP_N}` 位），共 `{reduced['accession_no'].n_unique()}` 份申报文件，其中有 `{repeat_filers.height}` 位管理人多次申报，`{unbelievable.height}` 份申报文件未通过隐含价格筛选
    print(
        f"    {_13F_BULK_QUARTER}: {reduced.height:,} of {full.height:,} positions, "
        f"{reduced['cik'].n_unique()} of {full['cik'].n_unique():,} managers "
        f"(notebook ranks {_13F_BULK_NOTEBOOK_TOP_N}), "
        f"{reduced['accession_no'].n_unique()} filings, {repeat_filers.height} of them "
        f"repeat filers, {unbelievable.height} failing the implied-price screen"
    )
    return [dst]


# --- 金融短语库 -----------------------------------------------------
#
# `sentences_allagree.parquet` 是 Malo et al. (2014) 语料库中所有标注者给出相同标签的
# 句子子集。原测试文件有 4,846 行，包含一致率达到 50% 门槛的全部语料，
# 文件名却表明它只含全体一致的 2,264 个句子。
# `10_text_feature_engineering/04_bert_finetuning` 使用该文件进行微调，
# 因此 CI 训练时用到了 2,582 个标注者意见不一的句子，
# 每个句子都沿用了语料库为其指定的标签。
#
# `load_financial_phrasebank(agreement=...)` 看似能发现这个问题，
# 实际却没有：它按 `agreement` 列筛选，而分发的文件都没有这一列，
# 所以该参数没有起到任何筛选作用。现在它按请求的一致率级别选择文件，
# 遇到未下载的级别就拒绝请求。生产数据之所以正确，
# 是因为其文件已经包含全体标注者一致同意的子集，因此这里直接复制该文件
# 就能修复问题，无需缩减。

PHRASEBANK_DIR = Path("alternative") / "text" / "financial_phrasebank"
PHRASEBANK = PHRASEBANK_DIR / "sentences_allagree.parquet"
PHRASEBANK_ROWS = 2264
PHRASEBANK_LABELS = 3


def build_financial_phrasebank(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制所有标注者意见一致的子集。
    """Copy the unanimous-agreement subset, verbatim."""
    dst = _copy_verbatim(
        source,
        output,
        PHRASEBANK,
        "the download script in data/alternative/text/README.md",
    )
    frame = pl.read_parquet(dst)
    if frame.height != PHRASEBANK_ROWS:
        raise ValueError(
            f"Production's {PHRASEBANK.name} holds {frame.height:,} rows, not the "
            f"{PHRASEBANK_ROWS:,} unanimous sentences the filename promises. The corpus "
            "at lower agreement levels is a different dataset and belongs in a "
            "differently named file."
        )
    if (labels := frame["label"].n_unique()) != PHRASEBANK_LABELS:
        raise ValueError(
            f"{PHRASEBANK.name} carries {labels} distinct labels, not {PHRASEBANK_LABELS}; "
            "a sentiment fixture missing a class trains and scores on a different task."
        )
    # 显示文字：`{PHRASEBANK.name}`：`{frame.height:,}` 个句子，`{labels}` 种标签，已原样复制
    print(f"    {PHRASEBANK.name}: {frame.height:,} sentences, {labels} labels, copied verbatim")
    return [dst]


# --- Polymarket 事件 --------------------------------------------------------
#
# 生产数据有 22 行，原测试数据只有三行，比
# `13_polymarket_prediction_markets` 按类别分组的面板小。
# 整个文件只有 5 KB，因此改为完整复制。

POLYMARKET = Path("prediction_markets") / "polymarket_events.parquet"


def build_polymarket_events(source: Path, output: Path) -> list[Path]:
    # 中文说明
    # 原样复制生产数据中的 Polymarket 事件面板。
    """Copy the production Polymarket event panel, verbatim."""
    dst = _copy_verbatim(
        source,
        output,
        POLYMARKET,
        "data/prediction_markets/download.py --provider polymarket",
    )
    frame = pl.read_parquet(dst)
    # 显示文字：`{POLYMARKET.name}`：`{frame.height}` 个事件，`{frame['symbol'].n_unique()}` 个市场，已原样复制
    print(
        f"    {POLYMARKET.name}: {frame.height} events, "
        f"{frame['symbol'].n_unique()} markets, copied verbatim"
    )
    return [dst]


DATASETS: tuple[Dataset, ...] = (
    Dataset(
        name="etfs",
        description=(
            f"{len(ETF_SYMBOLS)} ETFs of the 100 production carries, adjusted and "
            "unadjusted, with the date column stored as a Date"
        ),
        build=build_etfs,
        owns=(ETF_UNIVERSE, ETF_UNIVERSE_UNADJUSTED, ETF_METADATA),
        budget={"symbols": list(ETF_SYMBOLS)},
        entities={
            ETF_UNIVERSE.as_posix(): ("symbol", len(ETF_SYMBOLS)),
            ETF_UNIVERSE_UNADJUSTED.as_posix(): ("symbol", len(ETF_SYMBOLS)),
        },
    ),
    Dataset(
        name="crypto",
        description=(
            f"{len(CRYPTO_SYMBOLS)} perpetual futures of the 19 production carries, "
            "hourly bars with their 8-hour premium index and funding rate"
        ),
        build=build_crypto,
        owns=(CRYPTO_PERPS, CRYPTO_PREMIUM, CRYPTO_FUNDING),
        budget={
            "symbols": list(CRYPTO_SYMBOLS),
            "bars_through": CRYPTO_PERPS_END.isoformat(),
        },
        entities={
            CRYPTO_PERPS.as_posix(): ("symbol", len(CRYPTO_SYMBOLS)),
            CRYPTO_PREMIUM.as_posix(): ("symbol", len(CRYPTO_SYMBOLS)),
            CRYPTO_FUNDING.as_posix(): ("symbol", len(CRYPTO_SYMBOLS)),
        },
    ),
    Dataset(
        name="fx",
        description=(
            f"the whole production FX panel, {len(FX_PAIRS)} major and cross pairs at "
            "4h and daily, with UTC-aware timestamps at both frequencies"
        ),
        build=build_fx,
        owns=(FX_4H, FX_DAILY),
        budget={"pairs": list(FX_PAIRS), "subsample": "none"},
        entities={
            FX_4H.as_posix(): ("symbol", len(FX_PAIRS)),
            FX_DAILY.as_posix(): ("symbol", len(FX_PAIRS)),
        },
    ),
    Dataset(
        name="us_equities",
        description=(
            f"{len(US_EQUITIES_TICKERS)} tickers of the 3,199 production carries, "
            "spanning the size distribution rather than the top of it, full date range"
        ),
        build=build_us_equities,
        owns=(US_EQUITIES,),
        budget={"tickers": list(US_EQUITIES_TICKERS)},
        entities={US_EQUITIES.as_posix(): ("ticker", len(US_EQUITIES_TICKERS))},
    ),
    Dataset(
        name="fnspid_news",
        description=(
            f"the production headlines for {len(FNSPID_TICKERS)} of the "
            f"{len(US_EQUITIES_TICKERS)} us_equities tickers, from {FNSPID_START.isoformat()} to "
            "that panel's last date, so the price join has dates to land on"
        ),
        build=build_fnspid,
        owns=(FNSPID_NEWS,),
        budget={
            "tickers": list(FNSPID_TICKERS),
            "news_from": FNSPID_START.isoformat(),
            "news_through": "the last date in equities/market/us_equities/us_equities.parquet",
        },
        entities={FNSPID_NEWS.as_posix(): ("Stock_symbol", len(FNSPID_TICKERS))},
    ),
    Dataset(
        name="cme_futures",
        description=(
            "the whole 30-product production daily panel, with the hourly bars "
            f"reduced to the {len(CME_HOURLY_PRODUCTS)} products a notebook reads"
        ),
        build=build_cme_futures,
        owns=(CME_DAILY, CME_HOURLY, CME_SYMBOLS),
        budget={
            "daily": "none - setup.yaml declares 30 products and sizes the backtest for them",
            "hourly_products": list(CME_HOURLY_PRODUCTS),
        },
        entities={
            CME_DAILY.as_posix(): ("product", 30),
            CME_HOURLY.as_posix(): ("product", len(CME_HOURLY_PRODUCTS)),
        },
    ),
    Dataset(
        name="sp500_options",
        description=(
            f"{len(SP500_SYMBOLS)} S&P 500 underlyings across the share bars, the "
            "IV surface and the daily straddle panel, with the raw option chains "
            "reduced to the contracts that panel selects"
        ),
        build=build_sp500_options,
        # 逐项列出路径：options_eda/ 位于同一目录下，由其他程序生成，
        # 因此 --clean 不得删除它。
        owns=(SP500_BARS, SP500_SURFACE, SP500_STRADDLES, SP500_RAW_CHAIN),
        budget={
            "symbols": list(SP500_SYMBOLS),
            "raw_chain": "contracts entered by options_straddles_daily, full lifecycle",
            "min_surface_symbols_per_date": SP500_MIN_SURFACE_SYMBOLS_PER_DATE,
        },
        # 这里有意省略 options_straddles_daily：如果某个标的没有符合配对规则的跨式组合，
        # 它就不会出现在该面板中。因此，按构建规则，面板中的标的只是
        # 标的名单的子集，无须与整份名单完全一致。
        entities={
            SP500_BARS.as_posix(): ("symbol", len(SP500_SYMBOLS)),
            SP500_SURFACE.as_posix(): ("symbol", len(SP500_SYMBOLS)),
        },
    ),
    Dataset(
        name="nasdaq100_minute_bars",
        description=(
            f"{len(NASDAQ100_MINUTE_SYMBOLS)} symbols, every "
            f"{NASDAQ100_MINUTE_RUN_STRIDE}th run of "
            f"{NASDAQ100_MINUTE_RUN_SESSIONS} consecutive sessions kept whole at "
            "native one-minute spacing including extended hours, and every session "
            f"from {NASDAQ100_MINUTE_DENSE_FROM.isoformat()} on"
        ),
        build=build_nasdaq100_minute_bars,
        owns=(NASDAQ100_MINUTE_DIR,),
        budget={
            "symbols": list(NASDAQ100_MINUTE_SYMBOLS),
            "session_run": NASDAQ100_MINUTE_RUN_SESSIONS,
            "run_stride": NASDAQ100_MINUTE_RUN_STRIDE,
            "dense_from": NASDAQ100_MINUTE_DENSE_FROM.isoformat(),
            "bar_spacing": "1m (unchanged from production)",
            "parts_per_year": NASDAQ100_MINUTE_PARTS_PER_YEAR,
        },
        entities={
            NASDAQ100_MINUTE_DIR.as_posix(): ("symbol", len(NASDAQ100_MINUTE_SYMBOLS)),
        },
    ),
    Dataset(
        name="firm_characteristics",
        description=(
            f"{FIRM_CHAR_MAX_ENTITIES} most-observed anonymous firms per published "
            "split, built from the char/*.npz tensors so symbol identity survives"
        ),
        build=build_firm_characteristics,
        owns=(Path("equities") / "firm_characteristics",),
        budget={"max_entities": FIRM_CHAR_MAX_ENTITIES},
        entities={
            f"equities/firm_characteristics/firm_characteristics_{split}.parquet": (
                "symbol",
                FIRM_CHAR_MAX_ENTITIES,
            )
            for split, _, _ in FIRM_CHAR_SPLITS
        },
    ),
    Dataset(
        name="institutional_holdings_13f",
        description=(
            "the whole production 13F artifacts, already small enough to ship "
            "intact and carrying the SEC provenance columns readers filter on"
        ),
        build=build_institutional_holdings_13f,
        # 逐个列出文件，不列整个 13f/ 目录：同级的 bulk/ 目录由其他程序生成，
        # 因此 --clean 不得删除该目录。
        owns=tuple(Path("equities") / "positioning" / "13f" / name for name in _13F_FILES),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="cot",
        description=(
            "the whole production CFTC Commitment of Traders directory, every "
            "product intact, so list_cot_products() enumerates under CI what it "
            "enumerates for a reader"
        ),
        build=build_cot,
        owns=(COT_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="sec_filing_references",
        description=(
            "the whole production sp100 10-K and 8-K reference panels, and the "
            f"sp500 10-Q panel cut to {len(SEC_10Q_SYMBOLS)} symbols"
        ),
        build=build_sec_filing_references,
        # 逐个列出文件：每个文件都位于一个 reference/ 目录中，与 filings_download.py 为每份申报写出的文件同处一处，
        # 而 --clean 不得删除这些逐份生成的文件。
        owns=(SEC_10K_REFERENCE, SEC_8K_REFERENCE, SEC_10Q_REFERENCE),
        budget={"sp100_10k_8k": "none", "sp500_10q_symbols": list(SEC_10Q_SYMBOLS)},
        entities={SEC_10Q_REFERENCE.as_posix(): ("symbol", len(SEC_10Q_SYMBOLS))},
    ),
    Dataset(
        name="xbrl_fundamentals",
        description=(
            "the whole production XBRL quarterly fundamentals panel, which covers "
            "20 CIKs and is already fixture-sized"
        ),
        build=build_xbrl_fundamentals,
        # 单独列出该文件：同级的 filing_dates/ 是 xbrl_download.py 自用的 HTTP 缓存，
        # 不属于测试数据。
        owns=(XBRL_FUNDAMENTALS,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="form4",
        description=(
            "every Form 4 XML production carries, so the notebook that enumerates "
            "the ticker directories sees under CI what a reader sees"
        ),
        build=build_form4,
        owns=(FORM4_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="nasdaq_itch_messages",
        description=(
            f"the first {ITCH_ROWS_PER_SYMBOL} production ITCH add-order and trade "
            f"messages per symbol for {len(ITCH_SYMBOLS)} symbols, plus their stock "
            "directory rows, as a contiguous slice of the open rather than a sample"
        ),
        build=build_nasdaq_itch_messages,
        # 逐个列出文件，不列整个 messages/ 目录：其中另外七种消息类型的数据
        # 由 tests/generate_test_microstructure.py 合成，
        # 因此 --clean 不得删除它们。
        owns=tuple(
            ITCH_MESSAGES / message_type / "part-000000.parquet"
            for message_type in ITCH_MESSAGE_TYPES
        ),
        budget={
            "symbols": list(ITCH_SYMBOLS),
            "rows_per_symbol": ITCH_ROWS_PER_SYMBOL,
            "message_types": list(ITCH_MESSAGE_TYPES),
        },
        entities={
            (ITCH_MESSAGES / message_type / "part-000000.parquet").as_posix(): (
                "stock",
                len(ITCH_SYMBOLS),
            )
            for message_type in ITCH_MESSAGE_TYPES
        },
    ),
    Dataset(
        name="individual_futures_es",
        description=(
            "the whole production ES individual-contract panel, small enough to "
            "ship intact and carrying every contract month the roll demonstrates"
        ),
        build=build_individual_futures_es,
        # 单独列出该文件：同一目录中的 CL 和 NQ 都是合成数据。
        owns=(ES_INDIVIDUAL,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="fama_french_factors",
        description=(
            "every Fama-French factor parquet production carries, copied verbatim, "
            f"with the {len(FF_REQUIRED)} load_ff_factors() can name required"
        ),
        build=build_fama_french_factors,
        owns=(FF_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="aqr_factors",
        description=(
            "AQR's published factor parquets and their metadata, copied verbatim, "
            "without the source/ spreadsheets they were converted from"
        ),
        build=build_aqr_factors,
        owns=(AQR_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="fred_macro",
        description=(
            "the FRED macro panels production carries - aligned, raw, initial-release "
            "and their dictionaries and metadata - copied verbatim"
        ),
        build=build_fred_macro,
        owns=(MACRO_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="crypto_onchain",
        description="the DefiLlama TVL and CoinGecko on-chain series, copied verbatim",
        build=build_crypto_onchain,
        owns=(ONCHAIN_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="sp500_options_eda",
        description=(
            f"the {len(SP500_OPTIONS_EDA_SYMBOLS)} production underlyings over "
            f"{SP500_OPTIONS_EDA_YEARS[0]}-{SP500_OPTIONS_EDA_YEARS[-1]}, every session, "
            f"moneyness {SP500_OPTIONS_EDA_BAND[0]}-{SP500_OPTIONS_EDA_BAND[1]}, the "
            f"nearest {SP500_OPTIONS_EDA_NEAR_EXPIRATIONS} expirations plus "
            f"{SP500_OPTIONS_EDA_FAR_EXPIRATIONS} beyond "
            f"{SP500_OPTIONS_EDA_FAR_DAYS} days"
        ),
        build=build_sp500_options_eda,
        owns=tuple(
            SP500_OPTIONS_EDA_DIR / f"year={year}.parquet" for year in SP500_OPTIONS_EDA_YEARS
        ),
        budget={
            "symbols": list(SP500_OPTIONS_EDA_SYMBOLS),
            "sessions": "none - every trading day is kept",
            "moneyness_band": list(SP500_OPTIONS_EDA_BAND),
            "near_expirations_per_session": SP500_OPTIONS_EDA_NEAR_EXPIRATIONS,
            "far_expirations_per_session": SP500_OPTIONS_EDA_FAR_EXPIRATIONS,
            "far_threshold_days": SP500_OPTIONS_EDA_FAR_DAYS,
            "dte_window_required": list(SP500_OPTIONS_EDA_DTE_WINDOW),
            "clips": (
                "07_sp500_options_eda's SPREAD_BAND (0.5, 1.5) is clipped to the "
                "moneyness band; the deep wings are stale quotes and most of the rows"
            ),
        },
        entities={
            (SP500_OPTIONS_EDA_DIR / f"year={year}.parquet").as_posix(): (
                "symbol",
                len(SP500_OPTIONS_EDA_SYMBOLS),
            )
            for year in SP500_OPTIONS_EDA_YEARS
        },
    ),
    Dataset(
        name="institutional_holdings_13f_bulk",
        description=(
            f"every position of the {_13F_BULK_MANAGERS} managers reporting the most "
            f"value in the {_13F_BULK_QUARTER} filing window, whole filings only"
        ),
        build=build_13f_bulk_holdings,
        owns=(_13F_BULK,),
        budget={
            "quarter": _13F_BULK_QUARTER,
            "managers": _13F_BULK_MANAGERS,
            "notebook_ranks": _13F_BULK_NOTEBOOK_TOP_N,
            "filings": "whole - a manager keeps every position it reported",
        },
        entities={_13F_BULK.as_posix(): ("cik", _13F_BULK_MANAGERS)},
    ),
    Dataset(
        name="financial_phrasebank",
        description=(
            f"the {PHRASEBANK_ROWS:,} sentences every annotator labelled the same way, "
            "copied verbatim - which is the whole of what the filename promises"
        ),
        build=build_financial_phrasebank,
        owns=(PHRASEBANK,),
        budget={"subsample": "none", "agreement": "100% (unanimous)"},
    ),
    Dataset(
        name="polymarket_events",
        description="the whole production Polymarket event panel, copied verbatim",
        build=build_polymarket_events,
        owns=(POLYMARKET,),
        budget={"subsample": "none"},
    ),
)

DATASETS_BY_NAME = {dataset.name: dataset for dataset in DATASETS}


# 以下清单条目描述的测试数据已归其他数据集管理，
# 因此删除这些条目，不再重复声明。`sp500_daily` 描述的是
# build_sp500_options 写出的 equities/market/sp500/daily_bars.parquet，
# `nasdaq100` 描述的是 build_nasdaq100_minute_bars 写出的分钟 K 线。两个条目
# 沿用的都是目录重组前的路径和扩充样本前的数量：清单分别列有 20
# 和 3 个证券代码，磁盘上实际有 30 和 12 个。因此，这些测试数据虽然有构建程序，
# 读者查到的清单信息却是错的。
SUPERSEDED_SUBSETS = {
    "sp500_daily": "sp500_options",
    "nasdaq100": "nasdaq100_minute_bars",
}


def _owned_by(dataset: Dataset, rel: str) -> bool:
    # 中文说明
    # 判断 ``rel``（清单中的键，采用 POSIX 相对路径）是否属于该数据集。
    """Whether ``rel`` (manifest key, POSIX-relative) falls under the dataset."""
    return any(
        rel == owned.as_posix() or rel.startswith(f"{owned.as_posix()}/") for owned in dataset.owns
    )


def write_manifest(output: Path, built: dict[str, list[Path]]) -> Path:
    # 中文说明
    # 根据本次运行实际生成的文件重写 data/manifest.json。
    #
    # 只更新本次构建的数据集，未选中数据集的条目沿用原值。
    # 因此，使用 ``--dataset`` 单独构建一个数据集时，
    # 不会清空清单的其余部分。
    #
    # 对于重新构建的数据集，先根据其 ``owns`` 路径删除旧条目，再记录新条目。
    # 如果直接合并新旧条目，已经改名或不再生成的文件就会一直留在清单中，
    # 而这份清单是唯一一份记录测试数据集应当包含
    # 哪些文件的依据。
    """Rewrite data/manifest.json from what this run actually produced.

    Only the datasets built in this run are refreshed; entries for datasets not
    selected are carried over, so a single ``--dataset`` run does not blank the
    rest of the manifest.

    A rebuilt dataset's old entries are dropped before the new ones are recorded,
    keyed on its ``owns`` paths. Merging instead would leave an artifact that has
    been renamed or discontinued listed forever, and the manifest is the only
    record of what the fixture set is supposed to contain.
    """
    manifest_path = output / "manifest.json"
    manifest: dict = {"version": "1", "subsets": {}, "files": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault("subsets", {})
        manifest.setdefault("files", {})

    for name, paths in built.items():
        dataset = DATASETS_BY_NAME[name]
        manifest["subsets"][name] = {**dataset.budget, "description": dataset.description}
        manifest["files"] = {
            rel: entry for rel, entry in manifest["files"].items() if not _owned_by(dataset, rel)
        }
        for path in paths:
            rel = path.relative_to(output).as_posix()
            size = path.stat().st_size
            manifest["files"][rel] = {"size_bytes": size, "size_mb": round(size / 1e6, 2)}

    manifest["files"] = dict(sorted(manifest["files"].items()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def declared_subsets() -> dict[str, dict]:
    # 中文说明
    # 根据数据集声明，确定 ``manifest.json`` 的 ``subsets`` 部分应记录的内容。
    #
    # 每个已注册的 ``Dataset`` 恰好对应一个条目，没有其他条目。如果当时做了这项比对，
    # #652 合入当天就会发现问题：清单仍称 sp500_options
    # 保留 3 个“流动性最高”的标的，而构建程序按名称列出了 30 个标的。
    # 这个偏差一直无人察觉，直到排查某个案例研究中五个笔记本的失败原因花了一整天，
    # 才发现问题出在过时的测试数据上，笔记本本身并没有问题。
    """What ``manifest.json``'s ``subsets`` block has to say, from the declarations.

    One entry per registered ``Dataset`` and nothing else. This is the comparison
    that would have fired the day #652 landed: the manifest still said sp500_options
    kept 3 "most liquid" underlyings while the builder declared 30 named ones, and
    nothing noticed until a case study spent a day on five notebooks that were
    failing on the stale fixture rather than on anything in the notebooks.
    """
    return {
        dataset.name: {**dataset.budget, "description": dataset.description} for dataset in DATASETS
    }


def reconcile_manifest(output: Path) -> tuple[Path, dict]:
    # 中文说明
    # 重写 ``manifest.json``，使其准确描述磁盘上的测试数据集。
    #
    # 有两处内容会各自过时，此前两处都没有检查。每当构建程序发生变化却未重新生成数据，
    # ``subsets`` 部分就会与声明不符。
    # ``files`` 部分则会保留它曾记录过的每一条路径，因为
    # :func:`write_manifest` 只删除本次重建的数据集所辖的条目。因此，
    # 目录树重组后（``crypto/`` 改为 ``crypto/market/``，
    # equities、etfs、fx 和 futures 也做了相同调整），清单仍列着原路径下已不存在的文件，
    # 这与过时的采样配额一样会误导读者。
    #
    # 对于仍存在的路径，重新读取文件大小；对于已不存在的路径，删除相应条目。
    # 然后记录每个已声明数据集所辖路径下的全部文件，使这一部分完整描述
    # 声明中的测试数据集，而不局限于上次单独构建某个数据集时碰巧写出的文件。
    # 对于不属于任何声明的文件，已有条目只要对应文件仍存在就保留，但绝不新增条目，
    # 因为测试数据集应包含哪些文件由声明决定，
    # 不能仅凭目录里碰巧有哪些文件来确定。
    """Rewrite ``manifest.json`` so it describes the fixture set that is on disk.

    Two things go stale on their own and nothing was checking either. The ``subsets``
    block drifts from the declarations whenever a builder changes without a
    regeneration. The ``files`` block keeps every path it ever recorded, because
    :func:`write_manifest` only drops entries under the dataset being rebuilt - so a
    reorganization of the tree (``crypto/`` to ``crypto/market/``, and the same for
    equities, etfs, fx and futures) left the manifest listing files that are not
    there, which is the same wrong answer as a stale budget.

    Sizes are re-read for the paths that do exist; a path that does not is dropped.
    Every file under a declared dataset's own paths is then recorded, so the block
    describes the declared fixture set completely rather than whatever the last
    per-dataset run happened to write. Files under no declaration are kept if they
    exist and never added, because what belongs in the fixture set is a declaration
    and not whatever is in the directory.
    """
    manifest_path = output / "manifest.json"
    manifest: dict = {"version": "1", "subsets": {}, "files": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    manifest["subsets"] = declared_subsets()

    def record(rel: str, path: Path) -> None:
        size = path.stat().st_size
        files[rel] = {"size_bytes": size, "size_mb": round(size / 1e6, 2)}

    files: dict[str, dict] = {}
    for rel in sorted(manifest.get("files", {})):
        path = output / rel
        if path.is_file():
            record(rel, path)
    dropped = sorted(set(manifest.get("files", {})) - set(files))

    declared_paths = [owned for dataset in DATASETS for owned in dataset.owns]
    added = []
    for declared in declared_paths:
        root = output / declared
        found = [root] if root.is_file() else sorted(f for f in root.rglob("*") if f.is_file())
        for path in found:
            rel = path.relative_to(output).as_posix()
            if rel not in files:
                added.append(rel)
            record(rel, path)

    manifest["files"] = dict(sorted(files.items()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path, {"kept": len(files), "dropped": dropped, "added": sorted(added)}


def roots_overlap(source: Path, output: Path) -> str | None:
    # 中文说明
    # 返回这两个根目录不能一起使用的原因；如果可以一起使用，则返回 None。
    #
    # 测试数据与生产数据必须位于彼此独立的目录树中。如果两边使用同一路径，启用
    # ``--clean`` 会在构建程序读取生产环境的张量和 13F 文件前将它们删除；
    # 不启用该选项，复制操作则会把文件复制到自身。
    # 无论哪个目录嵌套在另一个目录中，其子目录都会面临同样的风险。
    """Return why these roots cannot be used together, or None.

    The fixture root and the production root have to be separate trees. With
    ``--clean`` the same path on both sides deletes the production tensors and 13F
    artifacts before the build reads them; without it, the copy would be a file
    onto itself. Nesting either way is the same hazard one level down.
    """
    if source == output:
        return f"--source and --output are the same directory: {source}"
    if output in source.parents:
        return f"--output {output} contains --source {source}"
    if source in output.parents:
        return f"--output {output} is inside --source {source}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Production data root to subsample from (e.g. ~/Dropbox/ml4t/data). "
        "Required unless --reconcile-manifest, which reads no production data.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fixture data root to write (the test-data repo's data/ directory)",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASETS_BY_NAME),
        help="Build only this dataset; repeatable. Default: all.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove each selected dataset's output directory before writing it",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report the plan, write nothing")
    parser.add_argument(
        "--reconcile-manifest",
        action="store_true",
        help=(
            "Rewrite data/manifest.json from the declarations and the files on disk, "
            "building nothing. --source is not read."
        ),
    )
    args = parser.parse_args()

    if args.reconcile_manifest:
        if args.dry_run:
            parser.error("--dry-run and --reconcile-manifest are mutually exclusive")
        output = args.output.expanduser().resolve()
        manifest_path, report = reconcile_manifest(output)
        print(f"Manifest: {manifest_path}")
        print(f"  subsets: {', '.join(sorted(declared_subsets()))}")
        # 显示文字：文件：已记录 `{report['kept']}` 个，因磁盘上不存在而移除 `{len(report['dropped'])}` 个，从已声明的路径新增 `{len(report['added'])}` 个
        print(
            f"  files: {report['kept']} recorded, {len(report['dropped'])} dropped as "
            f"not on disk, {len(report['added'])} added from a declared path"
        )
        for rel in report["dropped"]:
            # 显示文字：磁盘上不存在，已从清单移除：`{rel}`
            print(f"  dropped, not on disk: {rel}")
        return 0

    if args.source is None:
        parser.error("--source is required unless --reconcile-manifest is given")
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        parser.error(f"--source is not a directory: {source}")
    if overlap := roots_overlap(source, output):
        parser.error(overlap)

    selected = [DATASETS_BY_NAME[name] for name in (args.dataset or sorted(DATASETS_BY_NAME))]

    # 显示文字：=== ML4T 测试数据子采样工具 ===
    print("=== ML4T test-data subsampler ===")
    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Datasets: {', '.join(d.name for d in selected)}")
    print()

    if args.dry_run:
        for dataset in selected:
            print(f"  [dry-run] {dataset.name}: {dataset.description}")
        return 0

    output.mkdir(parents=True, exist_ok=True)
    built: dict[str, list[Path]] = {}
    for dataset in selected:
        print(f"  {dataset.name}: {dataset.description}")
        if args.clean:
            for owned in dataset.owns:
                target = output / owned
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
        built[dataset.name] = dataset.build(source, output)
        print()

    manifest_path = write_manifest(output, built)
    print(f"Manifest: {manifest_path}")
    total = sum(path.stat().st_size for paths in built.values() for path in paths)
    # 显示文字：已写入 `{sum((len(p) for p in built.values()))}` 个文件，共 `{total / 1000000.0:.1f}` MB
    print(f"Wrote {sum(len(p) for p in built.values())} files, {total / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
