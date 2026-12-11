# 中文说明
# XBRL 基本面面板为数值标注的日期不得早于其申报日期。
#
# `xbrl_download.py` 为每个 (cik, 财季) 组合构建一行，
# 并用多次调用 SEC Frames 得到的数据填充。对于每项事实，Frames 返回的是披露该期间数据的*最新*
# 申报文件中的值，因此同一季度的事实可能来自多份文件：
# 资产负债表来自按时提交的原始报告，利润表则来自较晚提交、
# 再次列报该期间比较数据的报告。
#
# 这些测试旨在防止一位读者于 2026-10-10 报告的缺陷：
# 行日期取自遇到的*第一个*申报编号，而非最后一个。这会把重述后的数值
# 标在原始报告的申报日期上，在专门讨论如何确保数据在相应时点确实可知的
# 笔记本中引入前视偏差。对默认的 20 个 CIK 统计发现，
# 118 对事实中有 109 对来自不同的申报文件，另一份文件的申报日期均较晚，
# 最多晚十二个月。
#
# 第二个缺陷是只读取 `filings.recent`。Submissions 将大型申报机构的较早文件
# 分页列在 `filings.files` 中，因此默认的 2022-2024 数据网格所需的 312 个申报编号中，
# 有 53 个无法通过只读 `recent` 找到。在面板中，
# 这会使 `announcement_date` 为空，按时点查询时相应的行
# 会被丢弃，且没有任何提示。
#
# 第三个缺陷由一位读者于 2026-12 报告，涉及一项来自非财务报表文件的事实。
# 委托投票说明书会在薪酬与业绩对照表中使用 NetIncomeLoss 标签。
# 当它是披露某一期间数据的最新文件时，Frames 就会返回其中的值。
# 实测发现，部分申报机构的这个值与 10-K 中的值相差 1000x。
# 来自不含财务报表的申报文件的事实不得进入面板，
# 也不得用于确定面板行的日期。
"""The XBRL fundamentals panel must not date a value before it was filed.

`xbrl_download.py` builds one row per (cik, fiscal quarter) and fills it from
several SEC Frames calls. Frames returns each fact as it appears in the *latest*
filing reporting that period, so a quarter's facts arrive from more than one
filing: the balance sheet from the timely original, the income statement from a
later comparative that re-reports it.

The bug these tests exist to prevent (reported by a reader, 2026-10-10) is the
row being dated by the *first* accession seen rather than the last. That
publishes a restated number under the original filing's date - lookahead, in a
notebook whose subject is point-in-time correctness. Measured over the default
20 CIKs: 109 of 118 paired facts came from a different filing, all of them filed
later, by up to twelve months.

The second bug is `filings.recent` being read alone. Submissions pages a large
filer's older filings into `filings.files`, so 53 of the 312 accessions the
default 2022-2024 grid needs are invisible to a reader of `recent` - which
reaches the panel as a null `announcement_date` and a row the as-of query drops
without saying so.

The third (reported by a reader, 2026-12) is a fact from a filing that is not a
financial statement. A proxy statement's pay-versus-performance table tags
NetIncomeLoss, and when it is the latest filing to report a period, Frames
returns its value - measured 1000x off the 10-K's for some filers. A fact from
a filing without financial statements must not reach the panel, and must not
date it.
"""

from __future__ import annotations

import importlib
import json
import sys

import polars as pl
import pytest

downloader = importlib.import_module("data.equities.fundamentals.xbrl_download")


def _filings(dates: dict[str, str], forms: dict[str, str] | None = None) -> pl.DataFrame:
    # 中文说明
    # 模拟 `_load_filings` 的返回结果：除非另有指定，每个申报编号对应的文件均为 10-Q。
    """What `_load_filings` returns: every accession is a 10-Q unless named."""
    forms = forms or {}
    return downloader._filings_frame(
        list(dates), list(dates.values()), [forms.get(a, "10-Q") for a in dates]
    )


def _panel(accessions: list[str]) -> pl.DataFrame:
    # 中文说明
    # 一行数据，其结构与 `_build_fundamentals` 传给 `_add_filing_dates` 的行相同。
    """One row of the shape `_build_fundamentals` hands to `_add_filing_dates`."""
    return pl.DataFrame(
        {
            "cik": [320193],
            "entity_name": ["Apple Inc."],
            "period_end": ["2024-09-28"],
            "accessions": [accessions],
            "assets": [364980000000.0],
        }
    )


def test_a_row_is_dated_by_its_latest_fact(tmp_path):
    # 中文说明
    # 不能用较早提交的资产负债表的申报日期为后来重述的营业收入标注日期。
    """The balance sheet filed first must not date a revenue restated later."""
    original = "0000320193-24-000123"
    comparative = "0000320193-25-000456"
    filings = _filings({original: "2024-11-01", comparative: "2025-10-31"})

    dated = downloader._add_filing_dates(_panel([original, comparative]), filings)

    assert dated.height == 1, "the row must survive dating"
    assert dated["filing_date"][0] == "2025-10-31", (
        "dated by the earlier filing: the row would claim a 2025 restatement was public in 2024"
    )
    assert dated["accession"][0] == comparative, (
        "`accession` must name the filing that `announcement_date` came from"
    )


def test_the_latest_fact_wins_whatever_order_the_frames_arrive_in(tmp_path):
    # 中文说明
    # 日期的确定不得取决于 Frames 循环先处理哪个概念。
    """Dating must not depend on which concept the Frames loop reached first."""
    early, late = "0000320193-24-000001", "0000320193-25-000002"
    filings = _filings({early: "2024-11-01", late: "2025-10-31"})

    forwards = downloader._add_filing_dates(_panel([early, late]), filings)
    backwards = downloader._add_filing_dates(_panel([late, early]), filings)

    assert forwards["filing_date"][0] == backwards["filing_date"][0] == "2025-10-31"


def test_an_unresolvable_accession_keeps_provenance_and_nulls_the_date(tmp_path):
    # 中文说明
    # 如果查不到某行的申报日期，就用空值表明日期未知，不能猜测。
    """A row whose filing dates do not resolve says so, rather than guessing."""
    filings = _filings({"0000000000-00-000000": "2024-01-01"})

    dated = downloader._add_filing_dates(_panel(["0000320193-24-999999"]), filings)

    assert dated["filing_date"][0] is None, "an unresolved accession must not invent a date"
    assert dated["accession"][0] == "0000320193-24-999999", (
        "the row must still record which filing it came from"
    )


def test_filing_dates_read_the_paged_submissions_documents(monkeypatch):
    # 中文说明
    # 只读取 `filings.recent` 会漏掉申报历史较长的机构早期的申报编号。
    """`filings.recent` alone hides an older filer's accessions."""
    recent = {
        "filings": {
            "recent": {
                "accessionNumber": ["0000320193-25-000456"],
                "filingDate": ["2025-10-31"],
                "form": ["10-K"],
            },
            "files": [{"name": "CIK0000320193-submissions-001.json"}],
        }
    }
    paged = {
        "accessionNumber": ["0000320193-24-000123"],
        "filingDate": ["2024-11-01"],
        "form": ["DEF 14A"],
    }

    class _Response:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return json.loads(json.dumps(self._payload))

    def fake_get(url, **_kwargs):
        return _Response(paged if "submissions-001" in url else recent)

    monkeypatch.setattr(downloader.requests, "get", fake_get)
    monkeypatch.setattr(downloader.time, "sleep", lambda _s: None)

    filings = downloader._fetch_filings(320193)
    mapping = dict(zip(filings["accession"], filings["filing_date"], strict=True))
    forms = dict(zip(filings["accession"], filings["form"], strict=True))

    assert mapping["0000320193-25-000456"] == "2025-10-31", "the recent block must still be read"
    assert mapping["0000320193-24-000123"] == "2024-11-01", (
        "the paged document was skipped: older accessions resolve to no filing date, "
        "and the panel drops those rows silently"
    )
    assert forms == {"0000320193-25-000456": "10-K", "0000320193-24-000123": "DEF 14A"}, (
        "each accession must keep its own form, or the statement filter judges nothing"
    )


def test_cik_732717_is_labelled_as_the_filer_that_files():
    # 中文说明
    # CIK 732717 对应 AT&T Inc.，发布时却被标成了 COST。
    """CIK 732717 is AT&T Inc.; it shipped labelled COST."""
    assert downloader.DEFAULT_CIK_TO_TICKER[732717] == "T"


def test_a_partly_resolved_row_is_not_dated_by_the_filing_that_did_resolve(tmp_path):
    # 中文说明
    # RoboRev 发现的遗漏：仅按*已查到申报日期*的事实中最晚的一项确定日期，也会引入前视偏差。
    #
    # 如果缺少申报日期的编号恰好对应提供重述值的比较报告，
    # 那么从其余文件中取最晚日期，就会把原始报告的日期赋给该行，
    # 而行中仍保留重述后的数值。这是从另一条路径触发了
    # 本模块旨在防止的同一缺陷。
    """The gap RoboRev found: dating by the latest *resolved* fact is lookahead.

    If the comparative that supplied the restated value is the accession whose
    filing date is missing, taking the latest of what remains hands the row the
    original's date while it still carries the restated number - the defect this
    module exists to prevent, arrived at from the other side.
    """
    original = "0000320193-24-000123"
    comparative = "0000320193-25-000456"
    # 只有原始报告能查到申报日期。
    filings = _filings({original: "2024-11-01"})

    dated = downloader._add_filing_dates(_panel([original, comparative]), filings)

    assert dated["filing_date"][0] is None, (
        "dated 2024-11-01 while carrying a value from a 2025 filing: a row whose "
        "facts do not all resolve has no knowable knowledge time"
    )
    assert dated["accession"][0] in {original, comparative}, (
        "the row must still record provenance even when it cannot be dated"
    )


def _frames(monkeypatch, facts: dict[tuple[str, str], list[dict]]) -> None:
    # 中文说明
    # 模拟 Frames API：(concept, period) -> Frames 返回的记录。
    """Stub the Frames API: (concept, period) -> the records Frames returns."""
    monkeypatch.setattr(downloader.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        downloader,
        "_fetch_xbrl_frame",
        lambda _taxonomy, concept, _unit, period, _verbose=False: facts.get((concept, period), []),
    )


def test_a_fact_from_a_proxy_statement_is_dropped_and_does_not_date_the_row(monkeypatch):
    # 中文说明
    # DEF 14A 中与 10-K 的值相差 1000x 的 NetIncomeLoss 不得进入面板。
    """A DEF 14A's NetIncomeLoss 1000x off the 10-K's must not reach the panel."""
    ten_k, proxy = "0001401564-23-000010", "0001401564-25-000099"
    _frames(
        monkeypatch,
        {
            ("Assets", "CY2022Q4I"): [
                {"cik": 1401564, "entityName": "X", "end": "2022-12-31", "accn": ten_k, "val": 5e9}
            ],
            ("NetIncomeLoss", "CY2022Q4"): [
                {"cik": 1401564, "entityName": "X", "end": "2022-12-31", "accn": proxy, "val": 4e11}
            ],
        },
    )
    filings = _filings(
        {ten_k: "2023-02-20", proxy: "2025-04-30"}, forms={ten_k: "10-K", proxy: "DEF 14A"}
    )

    raw = downloader._build_fundamentals({1401564}, ["Assets"], ["NetIncomeLoss"], [2022])
    kept, no_statements, unknown = downloader._drop_non_statement_facts(raw, filings)
    dated = downloader._add_filing_dates(kept, filings)

    assert (no_statements, unknown) == (1, 0)
    assert dated["netincomeloss"][0] is None, "the proxy statement's value reached the panel"
    assert dated["assets"][0] == 5e9, "the 10-K's own fact must survive"
    assert dated["filing_date"][0] == "2023-02-20", (
        "dated by the proxy statement: the 10-K's balance sheet would be held back two years"
    )
    assert not [c for c in dated.columns if c.endswith(downloader.ACCN_SUFFIX)]


@pytest.mark.parametrize("form", ["10-K/A", "8-K"])
def test_a_filing_that_carries_statements_is_kept(monkeypatch, form):
    # 中文说明
    # 10-K/A 重述财务报表，8-K 则可包含重新编制的报表。
    #
    # 丢弃其中任意一类都会把正确的值置空：默认 2022-2024 面板中来自 8-K 的八项事实
    # （KO 和 MSFT 重新编制的分部数据）均与 10-K 中的相应数值一致。
    """A 10-K/A restates the statements and an 8-K carries recast ones.

    Dropping either nulls a correct value: the eight 8-K facts in the default
    2022-2024 panel (KO and MSFT segment recasts) all equal the 10-K's.
    """
    amendment = "0000320193-24-000200"
    _frames(
        monkeypatch,
        {
            ("Assets", "CY2023Q4I"): [
                {
                    "cik": 320193,
                    "entityName": "A",
                    "end": "2023-12-30",
                    "accn": amendment,
                    "val": 1.0,
                }
            ]
        },
    )
    filings = _filings({amendment: "2024-06-01"}, forms={amendment: form})

    raw = downloader._build_fundamentals({320193}, ["Assets"], [], [2023])
    kept, no_statements, unknown = downloader._drop_non_statement_facts(raw, filings)

    assert (no_statements, unknown) == (0, 0)
    assert kept["assets"][0] == 1.0


def test_a_cache_written_before_forms_were_recorded_is_fetched_again(tmp_path, monkeypatch):
    # 中文说明
    # 旧缓存没有 `form` 字段，因此每项事实都会未经判断就通过筛选。
    """An old cache has no `form`, so every fact would pass the filter unjudged."""
    pl.DataFrame({"accession": ["a"], "filing_date": ["2024-01-01"]}).write_parquet(
        tmp_path / "CIK320193.parquet"
    )
    fetched = _filings({"a": "2024-01-01"}, forms={"a": "DEF 14A"})
    monkeypatch.setattr(downloader, "_fetch_filings", lambda _cik: fetched)
    monkeypatch.setattr(downloader.time, "sleep", lambda _s: None)

    filings = downloader._load_filings({320193: {"a"}}, tmp_path)

    assert filings["form"].to_list() == ["DEF 14A"]
    assert "form" in pl.read_parquet(tmp_path / "CIK320193.parquet").columns


def test_a_cache_that_predates_a_filing_is_fetched_again(tmp_path, monkeypatch):
    # 中文说明
    # 对于写入缓存之后才提交的委托投票说明书，仍须判断其文件类型。
    """A proxy statement filed after the cache was written must still be judged."""
    _filings({"old": "2023-02-20"}, forms={"old": "10-K"}).write_parquet(
        tmp_path / "CIK320193.parquet"
    )
    fetched = _filings(
        {"old": "2023-02-20", "new": "2026-04-08"}, forms={"old": "10-K", "new": "DEF 14A"}
    )
    monkeypatch.setattr(downloader, "_fetch_filings", lambda _cik: fetched)
    monkeypatch.setattr(downloader.time, "sleep", lambda _s: None)

    filings = downloader._load_filings({320193: {"old", "new"}}, tmp_path)

    assert dict(zip(filings["accession"], filings["form"], strict=True))["new"] == "DEF 14A"


@pytest.mark.parametrize("force_refresh", [False, True])
def test_a_failed_refresh_keeps_what_the_cache_already_knew(tmp_path, monkeypatch, force_refresh):
    # 中文说明
    # 重新获取数据时即使没有返回任何内容，也不能把已知来自 10-K 的事实变成来源未知的事实。
    """A refetch that returns nothing must not turn known 10-K facts into unknown ones."""
    cached = _filings({"old": "2023-02-20"}, forms={"old": "10-K"})
    cached.write_parquet(tmp_path / "CIK320193.parquet")
    before = (tmp_path / "CIK320193.parquet").read_bytes()
    monkeypatch.setattr(downloader, "_fetch_filings", lambda _cik: _filings({}))
    monkeypatch.setattr(downloader.time, "sleep", lambda _s: None)

    filings = downloader._load_filings(
        {320193: {"old", "new"}}, tmp_path, force_refresh=force_refresh
    )

    assert dict(zip(filings["accession"], filings["form"], strict=True)) == {"old": "10-K"}
    assert (tmp_path / "CIK320193.parquet").read_bytes() == before


def test_a_fact_whose_filing_is_not_listed_is_dropped(monkeypatch):
    # 中文说明
    # 文件类型未知时，无法区分该文件与委托投票说明书。
    """An unknown form is indistinguishable from a proxy statement's."""
    listed, unlisted = "0000320193-23-000001", "0000320193-26-000002"
    _frames(
        monkeypatch,
        {
            ("Assets", "CY2022Q4I"): [
                {"cik": 320193, "entityName": "A", "end": "2022-12-31", "accn": listed, "val": 1.0}
            ],
            ("NetIncomeLoss", "CY2022Q4"): [
                {
                    "cik": 320193,
                    "entityName": "A",
                    "end": "2022-12-31",
                    "accn": unlisted,
                    "val": 9.0,
                }
            ],
        },
    )
    filings = _filings({listed: "2023-02-20"}, forms={listed: "10-K"})

    raw = downloader._build_fundamentals({320193}, ["Assets"], ["NetIncomeLoss"], [2022])
    kept, no_statements, unknown = downloader._drop_non_statement_facts(raw, filings)

    assert (no_statements, unknown) == (0, 1)
    assert kept["netincomeloss"][0] is None
    assert kept["accessions"].to_list() == [[listed]]


def test_a_run_with_no_statement_fact_leaves_the_existing_panel_alone(tmp_path, monkeypatch):
    # 中文说明
    # 写入空面板会覆盖原本有效的文件，随后还会因空面板的列结构而出错。
    """Writing an empty panel would replace a good file and then fail on its schema."""
    proxy = "0001822479-26-040937"
    _frames(
        monkeypatch,
        {
            ("NetIncomeLoss", "CY2022Q4"): [
                {"cik": 1822479, "entityName": "S", "end": "2022-12-31", "accn": proxy, "val": -4e8}
            ]
        },
    )
    monkeypatch.setattr(
        downloader,
        "_fetch_filings",
        lambda _cik: _filings({proxy: "2026-04-08"}, {proxy: "DEF 14A"}),
    )
    panel = tmp_path / "equities" / "fundamentals" / "xbrl" / "fundamentals.parquet"
    panel.parent.mkdir(parents=True)
    pl.DataFrame({"cik": [1]}).write_parquet(panel)
    before = panel.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "xbrl_download.py",
            "--concepts",
            "NetIncomeLoss",
            "--years",
            "2022",
            "--ciks",
            "1822479",
            "--data-path",
            str(tmp_path),
        ],
    )

    assert downloader.main() == 1
    assert panel.read_bytes() == before
