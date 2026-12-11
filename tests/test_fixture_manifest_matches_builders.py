# 中文说明
# data/manifest.json 描述测试数据集，但以前没有检查它是否准确。
#
# `tests/create_test_data.py` 在构建时把各数据集声明的取样规模写入清单，之后却没有任何步骤将已提交清单与构建器比较。若改了构建器却未重新生成数据，夹具就会悄悄开始描述磁盘上不存在的内容。
#
# 这让一个案例白花了一天。清单仍声称 `sp500_options` 保留“流动性最高的”3 个标的，构建器却已按 #652 声明选取 30 个指名标的。取样方案完全不同，却没有重新生成数据。下游 `cs-sp500_options` 使 main 上五本笔记本报错，每次都是测试数据陈旧导致，但错误消息都指向笔记本本身。
#
# 检查分为两半。第二半解释了为什么本文件不能只有一条断言：
#
# - 无须读取数据的部分，将清单中的 `subsets` 与声明比较；若当时有此检查，#652 合入当天就会发现问题。
# - 读取数据的部分，将声明与磁盘上的实际夹具比较。2026-09-03 实测，清单与 `nasdaq100_minute_bars` 构建器都声明 6 个标的，夹具却实际含有 12 个。只检查清单是否等于构建器，两者都没有描述的错误夹具反而会通过。
"""data/manifest.json describes the fixture set, and nothing was checking that.

`tests/create_test_data.py` writes each dataset's declared budget into the
manifest at build time. Nothing compared the committed manifest against the
builder afterwards, so a builder change that was not followed by a regeneration
left the fixture silently describing data that is not on disk.

It cost a case study a day. The manifest still said `sp500_options` kept 3 "most
liquid" underlyings while the builder declared 30 named ones from #652 - a
different subsampling scheme entirely, never regenerated. Downstream,
`cs-sp500_options` failed five notebooks on main; every one was the stale
fixture, and the failure text pointed at the notebook.

Two halves, and the second is why this file is not one assertion:

- the data-free half compares the manifest's `subsets` against the declarations,
  which is the check that would have fired the day #652 landed;
- the data-backed half compares the declarations against the fixture on disk,
  which is what the first half cannot see. Measured 2026-09-03: the manifest and
  the `nasdaq100_minute_bars` builder agreed with each other on 6 symbols while
  the fixture carried 12, so manifest-equals-builder alone would have passed on a
  fixture neither of them described.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.create_test_data import (  # noqa: E402
    CRYPTO_PERPS,
    CRYPTO_PERPS_END,
    DATASETS,
    ETF_UNIVERSE,
    ETF_UNIVERSE_UNADJUSTED,
    FX_4H,
    FX_DAILY,
    SUPERSEDED_SUBSETS,
    declared_subsets,
)


@pytest.fixture
def fixture_root(test_data_dir: Path) -> Path:
    # 中文说明
    # 返回测试数据的检出目录；若不可用，则跳过测试。
    #
    # 这里通过 conftest 的 ``test_data_dir`` 解析目录。同一夹具会在会话期间改写 ML4T_DATA_PATH，运行完整测试套件时，该变量会指向生产根目录，因此这里不能直接从它取路径。用这些夹具声明核查生产数据，说明检查对象选错了，不能据此判定数据未通过检查。区分两种目录的依据是清单：生产目录没有这份清单。
    """The test-data checkout, or a skip.

    Resolved through conftest's ``test_data_dir`` rather than by reading
    ML4T_DATA_PATH here: that variable is rewritten during a session by the same
    fixture, and under a full-suite run it resolves to the production root, where
    these declarations are a category error rather than a failure. The manifest is
    what distinguishes the two - production has none.
    """
    if not (test_data_dir / "manifest.json").is_file():
        pytest.skip(f"{test_data_dir} is not a test-data checkout (no manifest.json)")
    return test_data_dir


@pytest.fixture
def manifest(fixture_root: Path) -> dict:
    return json.loads((fixture_root / "manifest.json").read_text())


# --- 检查声明本身，无须读取数据 ---


def test_no_superseded_entry_names_a_registered_dataset() -> None:
    # 中文说明
    # 已由其他键取代的清单键描述的是另一个数据集管理的夹具。
    #
    # 如果某个名称既是 `Dataset` 又是被取代的键，它就会在同一次运行中先被移除，再写回清单。
    """A superseded manifest key describes a fixture some other dataset owns.

    A name that is both a `Dataset` and a superseded key would be dropped from the
    manifest and written back into it by the same run.
    """
    assert not {dataset.name for dataset in DATASETS} & set(SUPERSEDED_SUBSETS)


def test_every_superseded_entry_names_the_dataset_that_owns_it() -> None:
    registered = {dataset.name for dataset in DATASETS}
    for name, owner in SUPERSEDED_SUBSETS.items():
        assert owner in registered, f"{name} is superseded by {owner}, which has no builder"


def test_every_reducing_builder_declares_something_measurable() -> None:
    # 中文说明
    # 构建器如果没有 `entities`，就没有可用于核查实际数据的指标。
    #
    # institutional_holdings_13f 是显式说明的例外。它在任何维度上都没有子采样，因此没有计数需要对照。
    """A builder with no `entities` is checked against nothing on the data side.

    institutional_holdings_13f is the exemption and states it: it subsamples on no
    axis, so there is no count to compare.
    """
    unmeasured = {
        dataset.name
        for dataset in DATASETS
        if not dataset.entities and dataset.budget.get("subsample") != "none"
    }
    assert not unmeasured, f"{sorted(unmeasured)} declare no entity count to check"


# --- 将清单与声明比较 ---


def test_the_manifest_subsets_are_exactly_the_declared_ones(manifest: dict) -> None:
    # 中文说明
    # 双向比较：清单里有未声明的条目，或声明的条目在清单中缺失，都是同一类错误。
    """Both directions: an undeclared entry and a missing one are the same defect."""
    assert sorted(manifest["subsets"]) == sorted(declared_subsets())


@pytest.mark.parametrize("name", sorted(declared_subsets()))
def test_the_manifest_records_what_the_declaration_says(name: str, manifest: dict) -> None:
    assert manifest["subsets"][name] == declared_subsets()[name], (
        f"data/manifest.json's {name} entry has drifted from tests/create_test_data.py. "
        "Regenerate the dataset, or rerun with --reconcile-manifest if only the "
        "declaration moved."
    )


def test_no_superseded_entry_came_back(manifest: dict) -> None:
    present = set(manifest["subsets"]) & set(SUPERSEDED_SUBSETS)
    assert not present, f"{sorted(present)} describe fixtures another dataset already owns"


# --- 将声明与磁盘上的夹具比较 ---


def test_every_file_the_manifest_lists_is_on_disk(fixture_root: Path, manifest: dict) -> None:
    # 中文说明
    # 在引入本检查之前，176 个条目中有 133 个仍指向重组以前的目录结构。
    #
    # 清单是测试数据集应包含哪些内容的唯一记录。列出不存在的文件，与声明了错误的取样规模一样，都会给出错误答案。
    """133 of 176 entries pointed at the pre-reorganization layout before this ran.

    A manifest listing files that are not there is the same wrong answer as a stale
    budget: it is the only record of what the fixture set is supposed to contain.
    """
    missing = [rel for rel in manifest["files"] if not (fixture_root / rel).is_file()]
    assert not missing, f"{len(missing)} manifest paths are not on disk, e.g. {missing[:5]}"


def _distinct(path: Path, column: str) -> int:
    # 中文说明
    # 统计 ``column`` 中不同取值的数量。遇到 Hive 分区目录时，采用与加载器相同的读取方式。
    #
    # CME 小时行情数据的 `product` 值仅存于路径中（`product=ES/year=2011/...`），Parquet 文件中没有这一列，因此扫描该目录树时，只有解析 Hive 分区才能读到这个实体维度。对于文件内已包含该列的目录树，`hive_partitioning=True` 对结果没有影响。纳斯达克 100 指数成分股的分钟线数据就采用这种布局。
    """Distinct values of ``column``, reading a hive directory the way its loader does.

    The CME hourly bars keep `product` in the path (`product=ES/year=2011/...`) and
    not in the parquet, so a non-hive scan of that tree cannot see the entity axis
    at all. `hive_partitioning=True` is a no-op on a tree whose files carry the
    column inline, which is the nasdaq100 minute-bar layout.
    """
    if not path.is_dir():
        return pl.scan_parquet(path).select(pl.col(column).n_unique()).collect().item()
    return (
        pl.scan_parquet(path / "**" / "*.parquet", hive_partitioning=True)
        .select(pl.col(column).n_unique())
        .collect()
        .item()
    )


def _declared_files(root: Path) -> dict[str, list[str]]:
    # 中文说明
    # 映射形式为 {数据集名称: 磁盘上该数据集声明路径下的文件}。
    """{dataset name: the files on disk under the paths it declares}."""
    declared = {dataset.name: dataset.owns for dataset in DATASETS}
    found = {}
    for name, paths in declared.items():
        files = []
        for declared_path in paths:
            path = root / declared_path
            if path.is_file():
                files.append(path.relative_to(root).as_posix())
            elif path.is_dir():
                files += [f.relative_to(root).as_posix() for f in path.rglob("*") if f.is_file()]
        found[name] = sorted(files)
    return found


@pytest.mark.parametrize("name", sorted(d.name for d in DATASETS))
def test_every_file_a_dataset_owns_is_listed_in_the_manifest(
    name: str, fixture_root: Path, manifest: dict
) -> None:
    # 中文说明
    # 还必须反向核对，尤其当加载器会递归扫描文件时。
    #
    # load_nasdaq100_bars 在 Hive 根目录下匹配 '**/*.parquet'。上一代遗留的分片会被一并合入面板，不会自动被新文件取代。从清单去磁盘查文件发现不了多余分片，从磁盘反查清单才能发现。
    """The other direction, and the one a recursive glob makes dangerous.

    load_nasdaq100_bars globs '**/*.parquet' under its hive root, so a part left
    behind by an earlier generation is unioned into the panel rather than replaced.
    Manifest-to-disk membership cannot see that; disk-to-manifest can.
    """
    listed = set(manifest["files"])
    unlisted = [rel for rel in _declared_files(fixture_root)[name] if rel not in listed]
    assert not unlisted, (
        f"{name} carries files the manifest does not list: {unlisted[:5]}. Either they are "
        "left over from an earlier generation, or the manifest needs --reconcile-manifest."
    )


@pytest.mark.parametrize(
    ("name", "rel", "column", "count"),
    [
        (dataset.name, rel, column, count)
        for dataset in DATASETS
        for rel, (column, count) in dataset.entities.items()
    ],
)
def test_a_built_fixture_carries_the_universe_its_builder_declares(
    name: str, rel: str, column: str, count: int, fixture_root: Path
) -> None:
    # 中文说明
    # 直接对照构建器自身的常量和实际数据，才能发现二者偏离。
    #
    # 2026-09-03 实测，清单和 nasdaq100_minute_bars 构建器都声明 6 个标的，夹具却含 12 个，因此只比较清单与构建器不能说明实际数据正确。按当时的构建器直接执行，还会再次缩小夹具，让加载器的通配扫描同时读入两代分片。
    """The builder's own constants against the data, which is where drift shows.

    Measured 2026-09-03: the manifest and the nasdaq100_minute_bars builder agreed
    with each other on 6 symbols while the fixture carried 12, so comparing the two
    proved nothing and the builder, run as it stood, would have narrowed the fixture
    back and left the loader's glob reading two generations at once.
    """
    path = fixture_root / rel
    if not path.exists():
        pytest.skip(f"{name}: {rel} is not in this checkout")
    observed = _distinct(path, column)
    assert observed == count, (
        f"{name}'s builder declares {count} distinct {column} in {rel} and the fixture "
        f"carries {observed}. Regenerate the dataset, or correct the builder."
    )


# --- 构建器对时间轴所作的处理 ---
#
# 单看实体数量发现不了任何这类变化，而对其中三个构建器而言，处理时间轴正是其职责超出简单筛选的原因。`etfs` 将午夜的 Datetime 降为 Date；`fx` 把 Date 和无时区的毫秒 Datetime 扩展为带 UTC 时区的微秒时间戳；`case_studies/fx_pairs` 还要把两种频率联结，所以必须统一表示。若误删一次类型转换，行数和实体数仍会完全相同。

TIMESTAMP_CONTRACT = [
    (ETF_UNIVERSE, pl.Date),
    (ETF_UNIVERSE_UNADJUSTED, pl.Date),
    (FX_4H, pl.Datetime("us", "UTC")),
    (FX_DAILY, pl.Datetime("us", "UTC")),
]


@pytest.mark.parametrize(
    ("rel", "dtype"), [(rel.as_posix(), dtype) for rel, dtype in TIMESTAMP_CONTRACT]
)
def test_a_built_fixture_stores_its_timestamps_the_way_its_builder_says(
    rel: str, dtype: pl.DataType, fixture_root: Path
) -> None:
    path = fixture_root / rel
    if not path.exists():
        pytest.skip(f"{rel} is not in this checkout")
    observed = pl.scan_parquet(path).collect_schema()["timestamp"]
    assert observed == dtype, (
        f"{rel} stores timestamp as {observed} and its builder writes {dtype}. "
        "A Datetime at midnight compares unequal to the Date it prints as."
    )


def test_the_crypto_bars_stop_where_the_builder_bounds_them(fixture_root: Path) -> None:
    # 中文说明
    # 设置边界是为了使行情柱不要超出据其构建的中间产物所覆盖的范围。
    #
    # 移除边界会在末尾增加既没有标签、也没有特征或折覆盖的行。cme_futures 夹具中日期落在星期六的记录正属此类。
    """The bound exists so the bars do not outrun the intermediates built on them.

    Removing it would add rows at the end that no label, feature or fold covers -
    which is what the cme_futures fixture's Saturday-dated rows were.
    """
    path = fixture_root / CRYPTO_PERPS
    if not path.exists():
        pytest.skip(f"{CRYPTO_PERPS} is not in this checkout")
    last = pl.scan_parquet(path).select(pl.col("timestamp").max()).collect().item()
    assert last == CRYPTO_PERPS_END, (
        f"{CRYPTO_PERPS} ends at {last} and the builder bounds it at {CRYPTO_PERPS_END}"
    )


# --- 构建器对日期范围所作的处理 ---
#
# 上述检查都不能发现夹具被截断。即使裁掉面板的一端，实体数量、清单条目和时间戳类型都可保持不变。其中五个构建器承诺为保留的实体提供完整生产历史，`crypto` 则承诺提供所声明边界内的数据。两种约定都用日期明确表示，并与夹具中的实际日期对照。
#
# 边界来自 2026-09-04 对夹具的实测。未来生产数据刷新并延长面板，应相应改变边界。这里刻意要求重新生成夹具的人显式更新这些日期。

DATE_RANGE_CONTRACT = [
    ("etfs/market/etf_universe.parquet", "timestamp", "2006-01-03", "2025-12-31"),
    ("etfs/market/etf_universe_unadjusted.parquet", "timestamp", "2006-01-03", "2025-12-31"),
    ("fx/market/4h.parquet", "timestamp", "2011-01-02 14:00:00+00:00", "2025-12-31 18:00:00+00:00"),
    (
        "fx/market/daily.parquet",
        "timestamp",
        "2011-01-03 00:00:00+00:00",
        "2025-12-31 00:00:00+00:00",
    ),
    (
        "crypto/market/perps_1h.parquet",
        "timestamp",
        "2020-01-01 00:00:00+00:00",
        "2025-12-29 23:00:00+00:00",
    ),
    ("equities/market/us_equities/us_equities.parquet", "date", "1962-01-02", "2018-03-27"),
    # 新闻样本的两端都受约束：从 FNSPID_START 开始，到价格面板的最后一个日期截止。`Date` 是生产数据中的字符串列，按字典序排列即可得到日期顺序。
    ("alternative/news/fnspid/fnspid_test.parquet", "Date", "2017-01-02", "2018-03-27"),
    (
        "futures/market/continuous/daily/continuous_daily.parquet",
        "session_date",
        "2011-01-03",
        "2025-12-31",
    ),
]


@pytest.mark.parametrize(("rel", "column", "first", "last"), DATE_RANGE_CONTRACT)
def test_a_built_fixture_spans_the_dates_its_builder_promises(
    rel: str, column: str, first: str, last: str, fixture_root: Path
) -> None:
    path = fixture_root / rel
    if not path.exists():
        pytest.skip(f"{rel} is not in this checkout")
    frame = pl.scan_parquet(path)
    observed_first = str(frame.select(pl.col(column).min()).collect().item())
    observed_last = str(frame.select(pl.col(column).max()).collect().item())
    assert (observed_first[: len(first)], observed_last[: len(last)]) == (first, last), (
        f"{rel} spans {observed_first} to {observed_last}, and its builder writes "
        f"{first} to {last}. A truncated panel keeps its entity count and its dtype."
    )


def test_the_news_fixture_lands_inside_the_price_panel(fixture_root: Path) -> None:
    # 中文说明
    # 上面的范围约定无法发现下面这项跨数据集的关系问题。
    #
    # `10_text_feature_engineering/07_news_return_signals` 是 FNSPID 夹具的唯一读取方，会将每条标题与 us_equities 的前瞻收益联结。若新闻样本不在价格面板窗口内，联结就会产生零行。两份文件即使各自通过计数、类型和范围检查，也可能完全没有交集。旧新闻夹具是 2020–2023 年间的 209 条合成标题，面板却止于 2018-03-27；笔记本最终写出空面板，并以退出码 0 结束。
    #
    # 股票代码是另一个必须重叠的维度。该夹具的五个新闻代码中，有两个在任何日期都没有价格记录，因此即使修正时间窗口也只能匹配三个代码。
    """The range contract above cannot see the relation this one is about.

    `10_text_feature_engineering/07_news_return_signals` is the only reader of the
    FNSPID fixture and it joins each headline to a us_equities forward return, so
    a news sample outside the price panel's window produces no rows at all. Both
    files can pass every count, dtype and range check here and still not intersect:
    the news fixture was 209 synthetic headlines over 2020-2023 against a
    panel ending 2018-03-27, and the notebook wrote an empty panel and exited 0.

    The ticker axis is half of it. Two of that fixture's five news tickers had no
    price rows under any date, so even a corrected window would have joined
    against three.
    """
    news_path = fixture_root / "alternative" / "news" / "fnspid" / "fnspid_test.parquet"
    price_path = fixture_root / "equities" / "market" / "us_equities" / "us_equities.parquet"
    for path in (news_path, price_path):
        if not path.exists():
            pytest.skip(f"{path.name} is not in this checkout")

    news = pl.scan_parquet(news_path).select(
        pl.col("Date").str.slice(0, 10).str.to_date().alias("day"),
        pl.col("Stock_symbol").alias("ticker"),
    )
    prices = pl.scan_parquet(price_path).select(
        pl.col("date").dt.date().alias("day"), pl.col("ticker")
    )

    shared_tickers = (
        news.select("ticker").unique().join(prices.select("ticker").unique(), on="ticker").collect()
    )
    orphans = (
        news.select("ticker")
        .unique()
        .join(prices.select("ticker").unique(), on="ticker", how="anti")
        .collect()["ticker"]
        .to_list()
    )
    assert not orphans, (
        f"the news fixture carries tickers the price panel has no rows for: {orphans}"
    )

    shared_days = news.join(prices, on=["day", "ticker"]).select(pl.len()).collect().item()
    assert shared_days > 0, (
        f"no (ticker, day) pair in the news fixture exists in the price panel, over "
        f"{shared_tickers.height} shared tickers. 07_news_return_signals joins on exactly "
        "that pair and will write an empty panel."
    )
