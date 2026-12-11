#!/usr/bin/env python3
# 中文说明
# 从 EDGAR 下载 SEC XBRL 基本面数据。
#
# SEC XBRL Frames API 提供指定日历期间的横截面快照，
# 涵盖各申报主体披露的 XBRL 概念。构建因子需要批量获取
# 基本面数据时，使用该 API 的开销远低于逐份解析
# 申报文件的 XML。
#
# 本下载器针对各个 CIK 与年份的组合，获取一组固定的资产负债表、
# 利润表和现金流量表概念，并关联 Submissions API 提供的申报日期，
# 确保数据在相应时点已公开。结果写入一个标准 Parquet 文件，
# 第 4 章的笔记本 04（`04_sec_xbrl_fundamentals.py`）
# 及任何下游因子笔记本均可通过
# `load_sec_xbrl_fundamentals()` 加载器读取。
#
# 对于每个事实值，Frames 都返回披露该期间数据的*最新*申报文件所载的值，
# 所以同一行的事实值常常来自多份文件：资产负债表数据来自按期提交的原始文件，
# 利润表数据则来自之后提交的比较报表，
# 两者可能相隔长达一年。因此，一行的日期取决于其中最后公开的事实值，
# 也就是整行数据均已公开的日期。若采用任何更早的申报日期，
# 就会把重述后的数值标记为在更早的日期已公开，
# 从而引入前视偏差。
#
# 只保留载有财务报表的申报文件中的事实值，包括 10-K、
# 10-Q、20-F、40-F 及其过渡期报告、8-K（载有重新编制的
# 报表），以及上述各类文件的修订版。委托投票说明书的薪酬与业绩
# 对照表也会标记 NetIncomeLoss。如果该说明书是披露该期间这一数值的
# 最新文件，Frames 就会将其作为该期间的最新值返回。
# SEC 数据用户实测发现，这些事实值与 10-K 中的数值相差 1000x。
# 剔除事实值后，对应概念置为空值，该行的日期由其余事实值决定。
#
# `$ML4T_DATA_PATH/equities/fundamentals/xbrl/` 下的输出布局：
#
#     fundamentals.parquet                 合并后的面板（所有请求的
#                                          概念 × CIK × 季度）
#     filing_dates/CIK{cik}.parquet        按 CIK 缓存申报编号 → filing_date
#                                          和表单类型的映射（避免重新运行时
#                                          再次请求 Submissions API）
#
# ``fundamentals.parquet`` 的字段结构：
#
#     symbol                从 CIK→symbol 映射取得的股票代码（对于通过
#                           --ciks 传入且股票代码未知的 CIK，
#                           此处为空字符串）
#     cik                   int
#     entity_name           SEC 公布的申报主体名称
#     fiscal_quarter_end    date  （XBRL 的 "end" 字段）
#     announcement_date     date  （该行最后公开的事实值的申报日期，
#                           见下文）
#     accession             str   （提供 announcement_date 的文件
#                           所对应的申报编号）
#     <concept>_lower       每个获取的概念对应一个数值列
#                           （例如 `assets`、`revenues`、`netincomeloss`）
#
# 用法：
#     # 默认：20 只主要美股，2022-2024 年，11 个标准概念
#     python data/equities/fundamentals/xbrl_download.py
#
#     # 扩大或缩小年份范围
#     python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024
#
#     # 仅获取一家公司的数据（按 CIK 指定）
#     python data/equities/fundamentals/xbrl_download.py --ciks 320193
#
#     # 覆盖默认概念（列表用逗号分隔，不使用分号。根据下方的概念列表
#     # 自动区分时点型与期间型概念）
#     python data/equities/fundamentals/xbrl_download.py --concepts Assets,Revenues,NetIncomeLoss
#
#     # 刷新缓存的申报日期（Submissions API）
#     python data/equities/fundamentals/xbrl_download.py --force-filing-dates
#
# 速率限制：SEC EDGAR 每秒最多接受 10 次请求。相邻请求之间暂停 0.2 秒，
# 这一设置较为保守，与其他 SEC 下载器一致。
"""Download SEC XBRL fundamentals from EDGAR.

The SEC XBRL Frames API exposes cross-sectional snapshots of every
filer's reported XBRL concepts for a given calendar period — far cheaper
than per-filing XML parsing when you need bulk fundamentals for factor
engineering.

This downloader fetches a fixed set of balance-sheet, income-statement,
and cash-flow concepts across a CIK/year grid, joins filing dates from
the Submissions API for point-in-time correctness, and writes a single
canonical parquet that Chapter 4 NB 04 (`04_sec_xbrl_fundamentals.py`)
and any downstream factor notebook can consume via the
`load_sec_xbrl_fundamentals()` loader.

Frames returns each fact as it appears in the *latest* filing reporting
that period, so one row's facts routinely come from several filings: the
balance sheet from the timely original, the income statement from a
comparative filed up to a year later. A row is therefore dated by the
last of its facts - the date everything in it was public. Dating it by
any earlier filing would publish a restated number under an earlier
date, which is lookahead.

Only facts from filings that carry financial statements are kept: 10-K,
10-Q, 20-F, 40-F, their transition reports, 8-K (which carries recast
statements) and the amendments of each. A proxy statement's pay-versus-
performance table also tags NetIncomeLoss, and Frames hands it back as the
latest value for its period when it is the latest filing to report one;
SEC users have measured those facts 1000x off the 10-K's. A dropped fact
leaves its concept null, and the row is dated by the facts that remain.

Output layout under `$ML4T_DATA_PATH/equities/fundamentals/xbrl/`:

    fundamentals.parquet                 joined panel (all requested
                                         concepts × CIKs × quarters)
    filing_dates/CIK{cik}.parquet        per-CIK accession → filing_date
                                         and form cache (avoids re-hitting
                                         Submissions API on re-runs)

Schema of ``fundamentals.parquet``:

    symbol                ticker from the CIK→symbol mapping (or empty
                          string for CIKs passed via --ciks that we
                          don't know the ticker for)
    cik                   int
    entity_name           SEC's reported entity name
    fiscal_quarter_end    date  (XBRL "end" field)
    announcement_date     date  (filing date of the LAST fact in the row;
                          see below)
    accession             str   (the accession that announcement_date
                          came from)
    <concept>_lower       one numeric column per fetched concept
                          (e.g. `assets`, `revenues`, `netincomeloss`)

Usage:
    # Default: 20 major US equities, 2022-2024, 11 standard concepts
    python data/equities/fundamentals/xbrl_download.py

    # Wider or narrower year range
    python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024

    # Restrict to a single company (CIK)
    python data/equities/fundamentals/xbrl_download.py --ciks 320193

    # Concept override (semicolon-free comma list; instant vs duration
    # is auto-detected from the concept list below)
    python data/equities/fundamentals/xbrl_download.py --concepts Assets,Revenues,NetIncomeLoss

    # Refresh cached filing dates (Submissions API)
    python data/equities/fundamentals/xbrl_download.py --force-filing-dates

Rate limits: SEC EDGAR caps at 10 req/sec. We sleep 0.2s between
requests — conservative and matches the rest of the SEC downloaders.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl
import requests

from utils.downloading import resolve_data_dir

XBRL_FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik_padded}.json"
SUBMISSIONS_BASE_URL = "https://data.sec.gov/submissions/"
HEADERS = {"User-Agent": "ML4T Book stefan@ml4trading.io"}

REQUEST_TIMEOUT = 30
RATE_LIMIT_S = 0.2

# 第 4 章笔记本 04 使用的 20 家大市值公司的默认 CIK → 股票代码映射。
# --ciks 可覆盖此列表。未知的 CIK 仍会保留，
# 其 symbol 字段为空。
DEFAULT_CIK_TO_TICKER: dict[int, str] = {
    320193: "AAPL",
    789019: "MSFT",
    1652044: "GOOGL",
    1018724: "AMZN",
    1326801: "META",
    1045810: "NVDA",
    1318605: "TSLA",
    19617: "JPM",
    200406: "JNJ",
    1403161: "V",
    732717: "T",
    1800: "ABT",
    2488: "AMD",
    886982: "GS",
    70858: "BAC",
    51143: "IBM",
    34088: "XOM",
    93410: "CVX",
    21344: "KO",
    78003: "PFE",
}

# 时点型概念：资产负债表项目。期间标识的后缀为 "I"。
DEFAULT_INSTANT_CONCEPTS: list[str] = [
    "Assets",
    "StockholdersEquity",
    "LongTermDebt",
    "CashAndCashEquivalentsAtCarryingValue",
    "Liabilities",
]

# 期间型概念：利润表和现金流量表项目。无后缀。
DEFAULT_DURATION_CONCEPTS: list[str] = [
    "Revenues",
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "GrossProfit",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
]

DEFAULT_CONCEPTS: list[str] = DEFAULT_INSTANT_CONCEPTS + DEFAULT_DURATION_CONCEPTS

# 这些申报表单的 XBRL 事实值来自财务报表。之所以纳入 8-K，
# 是因为公司重新编制以前期间的报表时（例如在业务分部调整后），会通过 8-K 提交重编报表。
# 2026-12-08 的核对结果显示，默认的
# 2022-2024 年面板中，八个来自 8-K 的事实值均与 10-K 的对应值相同。
# 其他带有 XBRL 标记的文件（委托投票说明书、注册声明）均予以剔除。
_STATEMENT_FORMS = ["10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F", "8-K"]
STATEMENT_FORMS: frozenset[str] = frozenset(_STATEMENT_FORMS + [f"{f}/A" for f in _STATEMENT_FORMS])

# 用于记录概念值来源申报编号的列名后缀。
ACCN_SUFFIX = "__accn"
DEFAULT_YEARS: list[int] = [2022, 2023, 2024]


def _fetch_xbrl_frame(
    taxonomy: str, concept: str, unit: str, period: str, verbose: bool = False
) -> list[dict] | None:
    # 中文说明
    # 获取一个 XBRL 数据帧（一个概念 × 一个日历期间）。
    """Fetch one XBRL frame (one concept × one calendar period)."""
    url = XBRL_FRAMES_URL.format(taxonomy=taxonomy, concept=concept, unit=unit, period=period)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        if verbose:
            # 显示文字：`{concept}`/`{period}`：请求错误（`{e}`）
            print(f"    {concept}/{period}: request error ({e})")
        return None
    if resp.status_code == 404:
        # 并非每个季度都会披露所有概念（例如银行的 GrossProfit）。
        # 404 是正常响应，不代表请求失败。
        return []
    if resp.status_code != 200:
        if verbose:
            print(f"    {concept}/{period}: HTTP {resp.status_code}")
        return []
    try:
        return resp.json().get("data", [])
    except ValueError:
        return []


def _get_json(url: str) -> dict | None:
    # 中文说明
    # 通过 GET 获取一份 Submissions JSON 文档，无法读取时返回 None。
    """GET one Submissions JSON document, or None if it cannot be read."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        return resp.json()
    except (requests.RequestException, ValueError):
        return None


def _fetch_filings(cik: int) -> pl.DataFrame:
    # 中文说明
    # 通过 Submissions API 获取一个 CIK 对应的 accession、filing_date 和 form。
    #
    # 该 API 将申报主体的历史记录分开存放：最新的申报记录位于
    # `filings.recent`，更早的记录则分页存放在
    # `filings.files` 列出的附加文档中。大市值公司短短两年的申报量
    # 就会超出 `recent` 的容量，因此只读取这一部分会导致较早的
    # 申报编号无法解析。结果是下游的
    # `announcement_date` 为空，按时点查询时会直接丢弃该行而不作提示。
    # 2026-10-12 对默认 20 个 CIK 在 2022-2024 年的数据进行核对，发现所需的 312 个
    # 申报编号中有 53 个不在 `recent` 中。读入分页文档后，全部 312 个编号
    # 均可解析。
    """Fetch accession, filing_date and form for one CIK via Submissions API.

    The API splits a filer's history: the most recent filings sit in
    `filings.recent`, and everything older is paged into the additional
    documents listed under `filings.files`. A large-cap filer overflows
    `recent` within a couple of years, so reading it alone leaves older
    accessions unresolvable — which surfaces downstream as a null
    `announcement_date` and a row an as-of query silently drops. Measured
    2026-10-12 on the default 20 CIKs over 2022-2024: 53 of the 312
    accessions the grid needs are outside `recent`, and all 312 resolve
    once the paged documents are read.
    """
    data = _get_json(SUBMISSIONS_URL.format(cik_padded=str(cik).zfill(10)))
    if data is None:
        return _filings_frame([], [], [])

    filings = data.get("filings", {})
    blocks = [filings.get("recent", {})]
    for page in filings.get("files", []):
        name = page.get("name")
        if not name:
            continue
        time.sleep(RATE_LIMIT_S)
        older = _get_json(f"{SUBMISSIONS_BASE_URL}{name}")
        if older is not None:
            blocks.append(older)

    accessions, dates, forms = [], [], []
    for block in blocks:
        n = len(block.get("accessionNumber", []))
        accessions += block.get("accessionNumber", [])
        dates += block.get("filingDate", [None] * n)
        forms += block.get("form", [None] * n)
    return _filings_frame(accessions, dates, forms).unique("accession", keep="first")


def _filings_frame(accessions: list, dates: list, forms: list) -> pl.DataFrame:
    return pl.DataFrame(
        {"accession": accessions, "filing_date": dates, "form": forms},
        schema={"accession": pl.String, "filing_date": pl.String, "form": pl.String},
    )


def _load_cached_filings(cache_dir: Path, cik: int) -> pl.DataFrame | None:
    # 中文说明
    # 返回缓存的申报记录。如果缓存不存在，或写入时尚未记录表单类型，则返回 None。
    """The cached filings, or None if absent or written before forms were recorded."""
    path = cache_dir / f"CIK{cik}.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    if "form" not in df.columns:
        return None
    return df.select("accession", "filing_date", "form")


def _save_cached_filings(cache_dir: Path, cik: int, filings: pl.DataFrame) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    filings.write_parquet(cache_dir / f"CIK{cik}.parquet")


def _load_filings(
    needed: dict[int, set[str]], cache_dir: Path, force_refresh: bool = False
) -> pl.DataFrame:
    # 中文说明
    # 获取 `needed` 中每个 CIK 的所有申报文件的 accession、filing_date 和 form。
    #
    # `needed` 将每个 CIK 映射到面板事实值所对应的来源申报编号。
    # 只要缺少其中一个编号，就说明缓存早于该次申报，需要重新获取数据。
    # 复用这份缓存会导致该文件的表单类型未知。
    """Accession, filing_date and form for every filing of every CIK in `needed`.

    `needed` maps each CIK to the accessions the panel's facts came from. A
    cache that lacks one of them predates that filing and is fetched again;
    reusing it would leave the filing's form unknown.
    """
    frames = []
    # 显示文字：`{len(needed)}` 个 CIK 的申报记录：
    print(f"  Filings for {len(needed)} CIK(s):")
    for i, (cik, accessions) in enumerate(sorted(needed.items()), 1):
        cached = _load_cached_filings(cache_dir, cik)
        if not force_refresh and cached is not None and accessions <= set(cached["accession"]):
            # 显示文字：[`{i}`/`{len(needed)}`] CIK `{cik}`：使用缓存（`{cached.height}` 份申报文件）
            print(f"    [{i}/{len(needed)}] CIK {cik}: cached ({cached.height} filings)")
            frames.append(cached)
            continue

        fetched = _fetch_filings(cik)
        time.sleep(RATE_LIMIT_S)
        # 显示文字：[`{i}`/`{len(needed)}`] CIK `{cik}`：已获取（`{fetched.height}` 份申报文件）
        print(f"    [{i}/{len(needed)}] CIK {cik}: fetched ({fetched.height} filings)")
        # 获取失败或仅获取部分数据时，必须保留缓存中已有的信息。
        merged = (
            fetched
            if cached is None
            else pl.concat([fetched, cached]).unique("accession", keep="first")
        )
        if fetched.height:
            _save_cached_filings(cache_dir, cik, merged)
        if merged.height:
            frames.append(merged)

    if not frames:
        return _filings_frame([], [], [])
    return pl.concat(frames).unique("accession", keep="first")


def _build_fundamentals(
    target_ciks: set[int],
    instant_concepts: list[str],
    duration_concepts: list[str],
    years: list[int],
    verbose: bool = False,
) -> pl.DataFrame:
    # 中文说明
    # 获取所有请求的概念与季度组合，仅保留目标 CIK 的数据。
    #
    # 每个 (cik, period_end) 对应一条记录，包含该期间披露的所有概念，
    # 并在 `<concept>__accn` 中记录每个概念值的来源申报编号。
    # Frames API 对每个事实值都返回披露该期间数据的*最新*申报文件所载的值，
    # 因此同一季度的事实值常常来自多份文件：
    # 资产负债表数据来自按期提交的原始文件，
    # 利润表数据则来自后来提交的比较报表。保留每个事实值的
    # 来源申报编号后，`_drop_non_statement_facts` 就能根据表单类型判断该值的取舍，
    # `_add_filing_dates` 则以保留下来的事实值中最晚的申报日期作为该行日期。
    """Fetch all requested concept/quarter pairs, filter to target CIKs.

    One record per (cik, period_end), carrying every concept reported for
    that period and, in `<concept>__accn`, the accession that supplied it.
    The Frames API returns each fact as it appears in the *latest* filing
    reporting that period, so a quarter's facts routinely arrive from
    several filings: the balance sheet from the timely original and the
    income statement from a later comparative. Keeping each fact's
    accession lets `_drop_non_statement_facts` judge it by its form and
    `_add_filing_dates` date the row by the last of what remains.
    """
    # (cik, period_end) → 按 (cik, quarter) 汇集各概念值的记录字典
    records: dict[tuple[int, str], dict] = {}

    periods = [(y, q) for y in years for q in range(1, 5)]
    total = len(periods)

    for i, (year, quarter) in enumerate(periods, 1):
        print(f"  [{i}/{total}] {year}Q{quarter}…", end="", flush=True)
        items = 0

        instant_period = f"CY{year}Q{quarter}I"
        for concept in instant_concepts:
            data = _fetch_xbrl_frame("us-gaap", concept, "USD", instant_period, verbose)
            time.sleep(RATE_LIMIT_S)
            if not data:
                continue
            for r in data:
                cik = r.get("cik")
                if cik not in target_ciks:
                    continue
                key = (cik, r.get("end"))
                rec = records.setdefault(
                    key,
                    {
                        "cik": cik,
                        "entity_name": r.get("entityName"),
                        "period_end": r.get("end"),
                    },
                )
                rec[concept.lower()] = r.get("val")
                rec[concept.lower() + ACCN_SUFFIX] = r.get("accn")
                items += 1

        duration_period = f"CY{year}Q{quarter}"
        for concept in duration_concepts:
            data = _fetch_xbrl_frame("us-gaap", concept, "USD", duration_period, verbose)
            time.sleep(RATE_LIMIT_S)
            if not data:
                continue
            for r in data:
                cik = r.get("cik")
                if cik not in target_ciks:
                    continue
                key = (cik, r.get("end"))
                rec = records.setdefault(
                    key,
                    {
                        "cik": cik,
                        "entity_name": r.get("entityName"),
                        "period_end": r.get("end"),
                    },
                )
                rec[concept.lower()] = r.get("val")
                rec[concept.lower() + ACCN_SUFFIX] = r.get("accn")
                items += 1

        print(f" ({items} items)")

    if not records:
        return pl.DataFrame()

    return pl.DataFrame(list(records.values()), infer_schema_length=None)


def _needed_accessions(df: pl.DataFrame) -> dict[int, set[str]]:
    # 中文说明
    # CIK -> 提供面板事实值的申报文件编号。
    """CIK -> the accessions that supplied the panel's facts."""
    accn_cols = [c for c in df.columns if c.endswith(ACCN_SUFFIX)]
    pairs = (
        df.select("cik", pl.concat_list(accn_cols).alias("accn"))
        .explode("accn")
        .drop_nulls()
        .unique()
    )
    needed: dict[int, set[str]] = {}
    for cik, accn in pairs.iter_rows():
        needed.setdefault(cik, set()).add(accn)
    return needed


def _drop_non_statement_facts(
    df: pl.DataFrame, filings: pl.DataFrame
) -> tuple[pl.DataFrame, int, int]:
    # 中文说明
    # 凡是无法确认来自含财务报表的申报文件的事实值，均置为空值。
    #
    # 返回面板及两项计数：一项是因来源表单不含财务报表而剔除的事实值数量，
    # 另一项是因 Submissions 未列出来源文件、无法确定表单类型
    # 而剔除的事实值数量。表单类型未知时也要剔除相应事实值，
    # 因为写入申报缓存之后才提交的委托投票说明书，
    # 在缓存中同样表现为类型未知。将各概念的申报编号列替换为 `accessions`，
    # 其中按顺序列出保留的事实值对应的申报编号。`_add_filing_dates` 据此
    # 确定该行的日期。若没有留下任何事实值，则丢弃整行。
    """Null every fact not known to come from a filing with financial statements.

    Returns the panel, the number of facts dropped because their filing's form
    carries no statements, and the number dropped because Submissions does not
    list their filing, so its form is unknown. An unknown form is dropped: a
    proxy statement filed after the filing cache was written looks exactly like
    one. Replaces the per-concept accession columns with `accessions`, the
    sorted accessions of the facts that remain, which `_add_filing_dates` dates
    the row by. A row with no fact left is dropped.
    """
    accn_cols = [c for c in df.columns if c.endswith(ACCN_SUFFIX)]
    concepts = [c.removesuffix(ACCN_SUFFIX) for c in accn_cols]
    forms = dict(zip(filings["accession"], filings["form"], strict=True))

    def form(accn_col: str) -> pl.Expr:
        return pl.col(accn_col).replace_strict(forms, default=None, return_dtype=pl.String)

    def from_statement(accn_col: str) -> pl.Expr:
        return form(accn_col).is_in(sorted(STATEMENT_FORMS)).fill_null(False)

    def count(condition) -> int:
        total = df.select(
            pl.sum_horizontal(
                [
                    (pl.col(c).is_not_null() & condition(a)).cast(pl.Int64)
                    for c, a in zip(concepts, accn_cols, strict=True)
                ]
            ).sum()
        ).item()
        return int(total or 0)

    unknown = count(lambda a: form(a).is_null())
    no_statements = count(lambda a: form(a).is_not_null() & ~from_statement(a))

    kept = df.with_columns(
        pl.when(from_statement(a)).then(pl.col(c)).otherwise(None).alias(c)
        for c, a in zip(concepts, accn_cols, strict=True)
    )
    kept = kept.with_columns(
        pl.concat_list(
            pl.when(pl.col(c).is_not_null()).then(pl.col(a))
            for c, a in zip(concepts, accn_cols, strict=True)
        )
        .list.drop_nulls()
        .list.unique()
        .list.sort()
        .alias("accessions")
    )
    kept = kept.filter(pl.col("accessions").list.len() > 0).drop(accn_cols)
    return kept, no_statements, unknown


def _add_filing_dates(df: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将公告日期关联到基本面数据面板。
    """Join announcement dates onto the fundamentals panel."""
    if df.is_empty():
        return df

    if filings.is_empty():
        return df.with_columns(
            pl.col("accessions").list.first().alias("accession"),
            pl.lit(None, dtype=pl.String).alias("filing_date"),
        ).drop("accessions")

    map_df = filings.select("accession", "filing_date")

    # 一行数据的可知时点是该行最后一个事实值公开的日期。
    # 若采用任何更早的日期，就会使某个值在实际申报之前就显示为已公开：
    # Frames API 返回的利润表重述值来自后来提交的比较报表，
    # 而资产负债表数据仍来自按期提交的
    # 原始文件。2026-10-12 对默认的 20 个 CIK 进行核对，发现 118 个配对事实值中有 109 个
    # 来自其他申报文件，并非原先用于确定该行日期的文件。这 109 个值的申报日期
    # 全都更晚，最长相差十二个月。取最晚日期是一种保守做法，
    # 可确保每个值在数据中的可用日期均不早于其实际公开日期。
    indexed = df.with_row_index("_row")
    resolved = (
        indexed.select("_row", "accessions")
        .explode("accessions")
        .rename({"accessions": "accession"})
        .join(map_df, on="accession", how="left")
    )

    dated = (
        resolved.filter(pl.col("filing_date").is_not_null())
        .sort(["_row", "filing_date", "accession"])
        .group_by("_row", maintain_order=True)
        .last()
    )

    # 统计该行有多少事实值无法确定申报日期。仅从已查明的日期中取最晚日期，
    # 比不给整行标注日期更糟：如果缺少的恰好是比较报表的日期，
    # 该行就会保留重述值，却被标上原始文件的日期，
    # 从而引入本函数要防止的前视偏差。只要有一个事实值的日期
    # 无法确定，就无法判断整行数据的可知时点。
    unresolved = (
        resolved.group_by("_row", maintain_order=True)
        .agg(pl.col("filing_date").null_count().alias("unresolved"))
        .select("_row", "unresolved")
    )

    # 无法确定日期的行仍保留一个申报编号，以便追溯来源。
    # 按时点查询时，该行会因日期为空而被排除。
    fallback = (
        resolved.sort(["_row", "accession"])
        .group_by("_row", maintain_order=True)
        .first()
        .select("_row", fallback_accession="accession")
    )

    return (
        indexed.drop("accessions")
        .join(dated, on="_row", how="left")
        .join(unresolved, on="_row", how="left")
        .join(fallback, on="_row", how="left")
        .with_columns(
            pl.when(pl.col("unresolved") > 0)
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(pl.col("filing_date"))
            .alias("filing_date"),
            pl.col("accession").fill_null(pl.col("fallback_accession")),
        )
        .drop("_row", "unresolved", "fallback_accession")
    )


def _finalize(df: pl.DataFrame, cik_to_ticker: dict[int, str]) -> pl.DataFrame:
    # 中文说明
    # 统一标准 Parquet 文件的列类型和列顺序。
    """Normalize column types + order for the canonical parquet."""
    if df.is_empty():
        return df

    df = df.with_columns(
        pl.col("cik").cast(pl.Int64).replace_strict(cik_to_ticker, default="").alias("symbol"),
        pl.col("period_end").str.to_date().alias("fiscal_quarter_end"),
    )

    if "filing_date" in df.columns:
        df = df.with_columns(
            pl.col("filing_date").str.to_date(strict=False).alias("announcement_date")
        ).drop("filing_date")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Date).alias("announcement_date"))

    leading = [
        "symbol",
        "cik",
        "entity_name",
        "fiscal_quarter_end",
        "announcement_date",
        "accession",
    ]
    concept_cols = [c for c in df.columns if c not in leading and c != "period_end"]
    return df.select(leading + sorted(concept_cols)).sort(["symbol", "fiscal_quarter_end"])


def _split_concepts(concepts: list[str]) -> tuple[list[str], list[str]]:
    # 中文说明
    # 将用户提供的概念列表分为（时点型、期间型）两组。
    #
    # DEFAULT_INSTANT_CONCEPTS 中的概念归为时点型，其余概念归为
    # 期间型。对于随下载器提供的概念，这种划分与其实际 XBRL 类型一致。
    # 用户如需添加新的时点型概念，可将其加入
    # DEFAULT_INSTANT_CONCEPTS。
    """Split a user-provided concept list into (instant, duration) buckets.

    Concepts in DEFAULT_INSTANT_CONCEPTS are instant; everything else is
    duration. This matches XBRL reality for the concepts we ship with.
    Users who want to add a new instant concept can extend
    DEFAULT_INSTANT_CONCEPTS.
    """
    known_instant = set(DEFAULT_INSTANT_CONCEPTS)
    instant = [c for c in concepts if c in known_instant]
    duration = [c for c in concepts if c not in known_instant]
    return instant, duration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download SEC XBRL fundamentals (Frames + Submissions APIs)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--concepts",
        type=str,
        default=",".join(DEFAULT_CONCEPTS),
        help=(
            "Comma-separated us-gaap concept names (default: "
            + ", ".join(DEFAULT_CONCEPTS)
            + "). Instant/duration split auto-detected."
        ),
    )
    parser.add_argument(
        "--years",
        type=str,
        default=",".join(str(y) for y in DEFAULT_YEARS),
        help=f"Comma-separated calendar years (default: {','.join(str(y) for y in DEFAULT_YEARS)})",
    )
    parser.add_argument(
        "--ciks",
        type=str,
        default=None,
        help=(
            "Comma-separated CIKs (default: 20 large-cap US equities). "
            "Unknown CIKs pass through with an empty symbol column."
        ),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override output root (default: $ML4T_DATA_PATH)",
    )
    parser.add_argument(
        "--force-filing-dates",
        action="store_true",
        help="Refresh the per-CIK filing-date cache instead of reusing it",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]
    if not concepts:
        # 显示文字：错误：--concepts 生成了空列表
        print("ERROR: --concepts produced an empty list")
        return 1
    instant, duration = _split_concepts(concepts)

    try:
        years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    except ValueError:
        # 显示文字：错误：--years 必须是用逗号分隔的整数年份列表
        print("ERROR: --years must be a comma-separated list of integer years")
        return 1

    if args.ciks:
        try:
            target_ciks = {int(c.strip()) for c in args.ciks.split(",") if c.strip()}
        except ValueError:
            # 显示文字：错误：--ciks 必须是用逗号分隔的整数列表
            print("ERROR: --ciks must be a comma-separated list of integers")
            return 1
    else:
        target_ciks = set(DEFAULT_CIK_TO_TICKER.keys())

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "fundamentals" / "xbrl"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "filing_dates"

    print()
    print(f"Output:         {output_dir}")
    # 显示文字：年份：          `{years}`
    print(f"Years:          {years}")
    print(f"CIKs:           {len(target_ciks)}")
    # 显示文字：时点型：        `{len(instant)}` 个概念
    print(f"Instant:        {len(instant)} concepts")
    # 显示文字：期间型：       `{len(duration)}` 个概念
    print(f"Duration:       {len(duration)} concepts")
    # 显示文字：申报记录缓存：   `{cache_dir}`
    print(f"Filing cache:   {cache_dir}")
    print()

    # 显示文字：正在获取 XBRL 数据帧…
    print("Fetching XBRL frames…")
    raw = _build_fundamentals(target_ciks, instant, duration, years, verbose=args.verbose)
    if raw.is_empty():
        # 显示文字：未获取到记录，无数据可写入。
        print("No records fetched — nothing to write.")
        return 1

    print()
    # 显示文字：正在读取申报记录…
    print("Reading filings…")
    filings = _load_filings(
        _needed_accessions(raw), cache_dir, force_refresh=args.force_filing_dates
    )
    statements, no_statements, unknown = _drop_non_statement_facts(raw, filings)
    # 显示文字：已剔除 `{no_statements:,}` 个在财务报表之外披露的事实值
    print(f"  Dropped {no_statements:,} fact(s) filed outside a financial statement")
    # 显示文字：已剔除 `{unknown:,}` 个事实值，Submissions 未列出其来源申报文件
    print(f"  Dropped {unknown:,} fact(s) whose filing Submissions does not list")
    if statements.is_empty():
        # 显示文字：没有任何事实值来自财务报表，无数据可写入。
        print("No fact came from a financial statement — nothing to write.")
        return 1
    with_dates = _add_filing_dates(statements, filings)

    panel = _finalize(with_dates, DEFAULT_CIK_TO_TICKER)

    out_path = output_dir / "fundamentals.parquet"
    panel.write_parquet(out_path)

    print()
    print(f"  → {out_path.name}")
    print(f"    rows:     {len(panel):,}")
    print(f"    CIKs:     {panel.select('cik').n_unique()}")
    print(f"    quarters: {panel.select('fiscal_quarter_end').n_unique()}")
    if "announcement_date" in panel.columns:
        have_date = panel.filter(pl.col("announcement_date").is_not_null()).height
        # 显示文字：已申报：    `{have_date:,}` 行具有 announcement_date
        print(f"    filed:    {have_date:,} rows with announcement_date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
