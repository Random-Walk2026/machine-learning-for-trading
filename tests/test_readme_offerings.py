# 中文说明
# `collect` 读取每一个已排期的班次，也读取所有没有日期的课程。
#
# README 中的开班表根据 Maven 主页数据生成。直到 2026-09-24，这张表都取自各门课程的 `next_live_cohort`，而该字段只保存一个班次。因此，一门课即使有两个开班日期，也只会展示较近的一个；如果当前班次已经开课，则什么也不展示。线上返回的数据里两种情况都有，但渲染出的区块看不出这两种情况，这个问题也因此持续了几个月都无人察觉。
#
# 对于没有开课日期的课程，同一张表也完全不显示。2026-09-24，两门完整课程恰好都属于这种情况：`ml4t-foundations` 提供可按自己的进度学习的名额，`research-to-production` 则有一个班次正在授课，尚未安排下一期。这两门课根据 `collect` 返回的第三个列表渲染。
"""`collect` reads every scheduled cohort, and every offering that carries no date.

The README's cohort table is generated from the Maven profile. Until 2026-09-24 it
was built from each course's `next_live_cohort`, which holds a single cohort, so a
course with two dates on the calendar advertised only the nearer one and a course
whose current cohort was already running advertised nothing at all. Both shapes are
in the live payload, and neither is visible in the rendered block, which is why this
ran for months without anyone noticing.

The same table shows nothing at all for an offering with no start date, which on
2026-09-24 was both full courses at once: `ml4t-foundations` sells a self-paced
seat and `research-to-production` had a cohort in session with no successor. They
render from `collect`'s third list.
"""

import importlib.util
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "update_offerings", REPO / ".github" / "scripts" / "update_offerings.py"
)
offerings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(offerings)

NOW = datetime(2026, 9, 24, tzinfo=UTC)


def test_closed_future_workshop_is_not_advertised_as_an_upcoming_offering():
    props = json.loads((REPO / "tests/fixtures/maven_closed_workshop_2026_10_19.json").read_text())
    _, cohorts, standing = offerings.collect(props, datetime(2026, 10, 19, tzinfo=UTC))
    assert {row["slug"] for row in cohorts} == {
        "agent-engineering",
        "research-to-production",
        "ml4t-ai-agents",
    }
    assert all(row["slug"] != "loop-engineering" for row in standing)
    rendered = offerings.render_all([], cohorts, standing)
    assert "loop-engineering" not in rendered
    assert "Nov 21, 2026" in rendered


def _course(
    course_id: int,
    slug: str,
    name: str,
    next_live: dict | None = None,
    fmt: str = "workshop",
) -> dict:
    return {
        "course_id": course_id,
        "course_slug": slug,
        "course_name": name,
        "course_description": f"{name}. Second sentence.",
        "course_format": fmt,
        "next_live_cohort": next_live,
    }


def _cohort(course_id: int, start: str, **over) -> dict:
    base = {
        "course_id": course_id,
        "start_date": start,
        "end_date": start,
        "visibility": "listed",
        "type": "live",
        "name": "Cohort",
    }
    base.update(over)
    return base


def _props(courses: list[dict], cohorts: list[dict]) -> dict:
    return {
        "courses": [],
        "paid_workshop_courses": courses,
        "course_cohorts": cohorts,
        "free_items": {"items": []},
    }


def test_two_future_cohorts_of_one_course_both_render():
    # 中文说明
    # 正是这种数据结构让 `agent-engineering` 第 4 期（Nov 21 2026）没有显示出来。
    """The shape that hid `agent-engineering` Cohort 4, Nov 21 2026."""
    props = _props(
        [_course(1, "agent-engineering", "Agents", {"start_date": "2026-10-03T14:00:00Z"})],
        [
            _cohort(1, "2026-10-03T14:00:00Z"),
            _cohort(1, "2026-11-21T15:00:00Z"),
        ],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["start"].date().isoformat() for c in cohorts] == ["2026-10-03", "2026-11-21"]


def test_a_course_with_no_next_live_cohort_still_renders_its_scheduled_one():
    # 中文说明
    # 当一个班次正在授课且尚未安排下一期时，`next_live_cohort` 为 None。
    """`next_live_cohort` is None while a cohort runs with no successor booked."""
    props = _props(
        [_course(2, "research-to-production", "R2P", None)],
        [_cohort(2, "2026-12-01T14:00:00Z")],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["slug"] for c in cohorts] == ["research-to-production"]


def test_past_unlisted_and_self_paced_cohorts_are_dropped():
    # 中文说明
    # 阴性对照：读取 `course_cohorts` 不应扩大对外展示的范围。
    """The negative control: reading `course_cohorts` must not widen what is advertised."""
    props = _props(
        [_course(3, "workshop", "Workshop", None)],
        [
            _cohort(3, "2026-06-27T14:00:00Z"),  # 已过去
            _cohort(3, "2026-12-01T14:00:00Z", visibility="unlisted"),
            _cohort(3, None, type="self_paced"),
            _cohort(3, "2026-12-08T14:00:00Z"),  # 读者唯一可以报名的班次
        ],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["start"].date().isoformat() for c in cohorts] == ["2026-12-08"]


def test_a_cohort_whose_course_is_absent_is_dropped():
    # 中文说明
    # `course_cohorts` 涵盖全校的班次，只有已列出的课程才有 URL。
    """`course_cohorts` covers the whole school; only listed courses have a URL."""
    props = _props([_course(4, "kept", "Kept", None)], [_cohort(99, "2026-12-01T14:00:00Z")])
    _, cohorts, _ = offerings.collect(props, NOW)
    assert cohorts == []


def test_a_self_paced_course_is_advertised_although_it_has_no_date():
    # 中文说明
    # `ml4t-foundations` 的数据结构：一个已列出的班次，类型为 self_paced，没有日期。
    """The `ml4t-foundations` shape: one listed cohort, type self_paced, no dates."""
    props = _props(
        [_course(5, "ml4t-foundations", "Foundations", None, fmt="full_course")],
        [_cohort(5, None, type="self_paced")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert [(c["slug"], c["mode"]) for c in standing] == [
        ("ml4t-foundations", "Self-paced, start any time")
    ]


def test_a_full_course_between_cohorts_is_advertised_without_a_date():
    # 中文说明
    # `research-to-production` 的情况：在 NOW 所指的时刻正在授课，之后没有排期。
    """The `research-to-production` shape: in session on NOW, nothing scheduled after."""
    props = _props(
        [_course(6, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(6, "2026-09-16T04:00:00Z", end_date="2026-12-02T21:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert [(c["slug"], c["mode"]) for c in standing] == [
        ("research-to-production", "Next cohort not yet scheduled")
    ]


def test_a_full_course_with_a_date_is_not_also_listed_as_standing():
    # 中文说明
    # 常设课程列表的阴性对照：列表不得重复列出表中已有的课程。
    """The negative control on the standing list: it must not duplicate the table."""
    props = _props(
        [_course(7, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(7, "2026-12-01T14:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert [c["slug"] for c in cohorts] == ["research-to-production"]
    assert standing == []


def test_a_workshop_between_cohorts_is_not_advertised():
    # 中文说明
    # 工作坊是单场活动，没有日期，就没有可以向读者推荐的场次。
    """A workshop is one event: with no date there is nothing to point a reader at."""
    props = _props(
        [_course(8, "loop-engineering", "Loop", None)],
        [_cohort(8, "2026-07-18T14:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert standing == []


def test_an_undated_offering_shares_the_dated_table():
    # 中文说明
    # 每个主题使用一张表，因此自学名额和按期开班的课程会列在同一张表中。
    #
    # 此前的两张表按排期方式划分，结果是仓库大多数读者想找的课程被放在了“日程表上暂无日期的课程”这个标题下。现在改用 `When` 单元格区分排期方式。
    """One table per theme, so a self-paced seat and a cohort sit in the same one.

    The two tables this replaces were cut by scheduling mechanics, which put the
    course most readers of the repository want under a heading reading "Courses with
    no date on the calendar". The `When` cell carries the distinction instead.
    """
    props = _props(
        [_course(9, "ml4t-foundations", "Foundations", None, fmt="full_course")],
        [_cohort(9, None, type="self_paced")],
    )
    lessons, cohorts, standing = offerings.collect(props, NOW)
    block = offerings.render_all(lessons, cohorts, standing)
    assert "| When | Offering | What you leave with |" in block
    assert "| Self-paced | [Foundations](" in block
    target = urlsplit(re.search(r"\[Foundations\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/stefan-jansen/ml4t-foundations"
    assert "| Offering | How it runs | What you leave with |" not in block
    assert "Nothing is on the calendar right now" not in block


def test_an_undated_offering_sorts_above_a_dated_one():
    # 中文说明
    # 如果今天就能开始学习，读者应该一眼就能看出来，无须逐项查看日期栏。
    """A reader who can start today should not read a date column to find that out."""
    props = _props(
        [
            _course(9, "ml4t-foundations", "Foundations", None, fmt="full_course"),
            _course(10, "research-to-production", "R2P", None, fmt="full_course"),
        ],
        [_cohort(9, None, type="self_paced"), _cohort(10, "2026-12-03T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert block.index("| Self-paced |") < block.index("| Dec 3, 2026 |")


def test_two_cohorts_of_one_course_render_as_one_row_carrying_both_dates():
    # 中文说明
    # #1130 要求两个日期都显示出来，但不应为此重复列出两行。
    #
    # 标题和简介都取自课程本身，因此为第二个班次另列一行，会重复除日期之外的所有单元格。两个日期应合并到同一行。
    """#1130 required both dates to appear; two identical rows is not how.

    The title and the blurb come from the course, so a second cohort repeats every
    cell but the date. The dates merge into the one row instead.
    """
    props = _props(
        [_course(11, "agent-engineering", "Agent Engineering", None)],
        [_cohort(11, "2026-10-03T14:00:00Z"), _cohort(11, "2026-11-21T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert "| Oct 3, 2026 \u00b7 Nov 21, 2026 |" in block
    assert block.count("[Agent Engineering]") == 1


def test_an_unmapped_slug_still_renders():
    # 中文说明
    # 新课程不能因为一个字典未更新就从首页消失。
    #
    # #1130 和 #1132 都是这种故障的实例，而引入主题映射又可能让同样的问题重现。OTHER_THEME 回退机制的阴性对照：即使 THEMES 中没有该课程的 slug，对应行也仍然显示在页面上。
    """A new course must not vanish from the front page because a dict was not updated.

    That is the failure #1130 and #1132 were both instances of, and a theme map is a
    fresh way to reintroduce it. Negative control for the OTHER_THEME fallback: the
    slug is absent from THEMES and the row is still on the page.
    """
    assert "brand-new-course" not in offerings.THEMES
    props = _props(
        [_course(12, "brand-new-course", "Brand New", None)],
        [_cohort(12, "2026-10-03T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Brand New\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/stefan-jansen/brand-new-course"


def test_a_theme_with_nothing_scheduled_renders_no_heading():
    # 中文说明
    # 主题标题下空无一项，会让人以为课程已被取消。
    """An empty theme heading reads as an offering that was cancelled."""
    props = _props(
        [_course(13, "loop-engineering", "Loop", None)],
        [_cohort(13, "2026-10-24T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert "### Coding agents" in block
    assert "### Agentic systems" not in block


def test_display_names_drop_the_prefix_the_heading_already_carries():
    assert (
        offerings.display_name("ml4t-foundations", "ML for Trading: Foundations") == "Foundations"
    )
    assert (
        offerings.display_name(
            "research-to-production", "ML for Trading: From Research to Production"
        )
        == "Research to Production"
    )
    # 没有对应条目的课程沿用 Maven 上的名称。
    assert (
        offerings.display_name("agent-engineering", "Engineering a Thing") == "Engineering a Thing"
    )


def test_a_free_lesson_is_themed_by_title_most_specific_first():
    # 中文说明
    # 关键词是有意设置成相互重叠的，因此这里测试的是匹配顺序。
    """The keywords overlap on purpose, so the order is the behaviour under test."""
    theme = offerings.theme_for_lesson
    # 标题提到了“编程智能体”，没有提到其他主题，因此更具体的规则优先。
    assert theme("How to Be Productive with Coding Agents, Beyond Code") == "coding-agents"
    # 标题两次提到智能体，一次提到交易；先检查交易，因此归入交易主题。
    assert theme("How AI Agents Change the ML for Trading Workflow") == "ml4t"
    assert theme("Why Multi-Agent Systems Break, and How To Fix It") == "agents"
    # 阴性对照：一个关键词都未匹配时，应使用默认主题，不能丢弃该条目。
    assert theme("A session about nothing in particular") == offerings.OTHER_THEME


def test_generated_paid_links_preserve_the_direct_course_and_campaign_across_refreshes():
    props = _props(
        [_course(10, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(10, "2026-12-03T17:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Research to Production\]\(([^)]+)\)", block).group(1))
    assert (target.netloc, target.path) == ("maven.com", "/stefan-jansen/research-to-production")
    assert parse_qs(target.query) == {
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["r2p_20261203"],
        "utm_content": ["readme_offering_research_to_production"],
    }
    assert offerings.tag_readme_urls(block, block) == offerings.tag_readme_urls(
        offerings.tag_readme_urls(block, block), block
    )


def test_a_multicohort_row_does_not_claim_its_single_link_promotes_one_specific_cohort():
    props = _props(
        [_course(11, "agent-engineering", "Agent Engineering", None)],
        [_cohort(11, "2026-10-03T14:00:00Z"), _cohort(11, "2026-11-21T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Agent Engineering\]\(([^)]+)\)", block).group(1))
    assert parse_qs(target.query)["utm_campaign"] == ["agent_workshop"]


def test_a_tag_only_refresh_cannot_change_the_copy_discount_destination_or_affiliate():
    props = _props(
        [_course(10, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(10, "2026-12-03T17:00:00Z")],
    )
    original = (
        "[Course](https://maven.com/stefan-jansen/research-to-production?promoCode=R2P-OCT) "
        "[Primer](https://ml4trading.io/primer/) [Book](https://amzn.to/4eigy2F)\n"
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    refreshed = offerings.tag_readme_urls(original, block)
    target = urlsplit(re.search(r"\[Course\]\(([^)]+)\)", refreshed).group(1))
    assert parse_qs(target.query)["promoCode"] == ["R2P-OCT"]
    assert parse_qs(target.query)["utm_campaign"] == ["r2p_20261203"]
    assert "[Book](https://amzn.to/4eigy2F)" in refreshed
    pattern = r"https://[^\s)]+"
    assert re.sub(pattern, "URL", original) == re.sub(pattern, "URL", refreshed)
    primer = urlsplit(re.search(r"\[Primer\]\(([^)]+)\)", refreshed).group(1))
    assert primer.path == "/primer/"
    assert parse_qs(primer.query)["utm_source"] == ["github"]


def test_a_generated_free_lesson_has_its_native_campaign_and_stays_a_direct_signup_link():
    props = _props([], [])
    props["free_items"] = {
        "items": [
            {
                "title": "Agents for research",
                "slug": "166231",
                "start_datetime": "2026-10-21T15:00:00Z",
                "duration_minutes": 30,
            }
        ]
    }
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Agents for research\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/p/166231"
    assert parse_qs(target.query)["utm_campaign"] == ["agent_ll_20261021"]
    assert parse_qs(target.query)["utm_content"] == ["readme_lesson_166231"]


def test_research_series_links_to_the_series_while_members_are_upcoming():
    props = _props([], [])
    props["free_items"]["items"] = [
        {
            "slug": "4a6aef",
            "title": "Build a Research Agent",
            "start_datetime": "2026-11-12T16:00:00Z",
        },
        {"slug": "bb56cd", "title": "Open-Source Tools", "start_datetime": "2026-11-25T16:00:00Z"},
    ]
    now = datetime(2026, 11, 12, 20, tzinfo=UTC)
    block = offerings.render_all(*offerings.collect(props, now))
    target = urlsplit(re.search(r"https://maven.com/lls/4a6aef[^)]+", block).group())
    assert parse_qs(target.query) == {
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["lesson_4a6aef"],
        "utm_content": ["readme_lesson_4a6aef"],
    }
    assert "/p/4a6aef" not in block
    assert "/p/bb56cd" in block
    after = datetime(2026, 11, 25, 17, tzinfo=UTC)
    assert "/lls/4a6aef" not in offerings.render_all(*offerings.collect(props, after))


def test_december_trading_workshop_offer_keeps_tracking_inside_its_eastern_window():
    props = _props(
        [_course(1, "ml4t-ai-agents", "Trading workshop")],
        [_cohort(1, "2026-12-12T15:00:00Z")],
    )
    before_cutoff = datetime(2026, 12, 12, 14, 59, tzinfo=UTC)
    block = offerings.render_all(*offerings.collect(props, before_cutoff))
    target = urlsplit(re.search(r"\[Trading workshop\]\(([^)]+)\)", block).group(1))
    assert parse_qs(target.query) == {
        "promoCode": ["ML4T-WS-50"],
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["trading_workshop_20261212"],
        "utm_content": ["readme_offering_ml4t_ai_agents"],
    }
    before_start = datetime(2026, 11, 1, 3, 59, tzinfo=UTC)  # 美国东部时间 Oct 31，23:59
    assert "promoCode" not in offerings.render_all(*offerings.collect(props, before_start))
    props["course_cohorts"] = [_cohort(1, "2027-01-23T15:00:00Z")]
    assert "promoCode" not in offerings.render_all(*offerings.collect(props, before_cutoff))


def test_hand_written_placement_tag_survives_a_refresh():
    # 中文说明
    # 指向同一路径的两个链接各有自己的展示位置，刷新时不得将两者合并。
    #
    # ``tag_readme_urls`` 过去只用 ``(hostname, path)`` 作为替换时的键，并默认使用从路径推导出的 ``utm_content``，导致生成区块之外手动写入的位置标签被覆盖。于是，README 中两个指向 ``/primer/`` 的链接都被上报为 ``readme_resources_primer``，版本选择指南的点击量也被计入了“配套资源”。
    """Two links to one path are two placements, and the refresh must not merge them.

    ``tag_readme_urls`` keyed its replacement on ``(hostname, path)`` alone and fell back
    to a path-derived ``utm_content``, so a placement tag written by hand outside the
    generated block was overwritten. Both README links to ``/primer/`` then reported as
    ``readme_resources_primer`` and the edition-guidance clicks were counted under
    Companion Resources.
    """
    text = (
        "- [primers](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme"
        "&utm_campaign=ml4t_resources&utm_content=readme_reading_path) up top\n"
        "- [primers](https://ml4trading.io/primer/) further down\n"
    )
    out = offerings.tag_readme_urls(text, "")

    assert "utm_content=readme_reading_path" in out, (
        "the hand-written placement tag was overwritten by the path-derived default"
    )
    assert "utm_content=readme_resources_primer" in out, (
        "the untagged link should still receive the path-derived default"
    )


def _free(slug: str, title: str, start: str) -> dict:
    return {"slug": slug, "title": title, "start_datetime": start, "duration_minutes": 60}


def _free_props(items: list[dict]) -> dict:
    return {
        "courses": [],
        "paid_workshop_courses": [],
        "course_cohorts": [],
        "free_items": {"items": items},
    }


def test_a_session_that_already_ran_is_advertised_for_its_recording():
    # 中文说明
    # `collect` 会丢弃所有已结束的免费场次，因此 README 过去一场也不展示。
    #
    # 已结束的课程页面仍接受报名，并向报名者发送录像；README 丢掉的正是这个报名入口。2026-12-02，线上返回的数据中有两场课是在此前两周内举办的，生成的区块却一场也没提到。
    """`collect` drops every past free item, so the README advertised none of them.

    A past lesson page keeps taking registrations and sends the recording, which is
    the signup route the README was throwing away: on 2026-12-02 the live payload
    held two sessions that had run in the previous fortnight and the generated block
    named neither.
    """
    props = _free_props(
        [
            _free("bb56cd", "Open-Source Tools for ML Trading Research", "2026-11-25T16:00:00Z"),
            _free("71e502", "ML for Trading: From Data to AI Agents", "2026-12-23T16:00:00Z"),
        ]
    )
    now = datetime(2026, 12, 2, tzinfo=UTC)

    recent = offerings.recent_lessons(props, now)
    assert [r["slug"] if "slug" in r else r["url"] for r in recent] == [
        "https://maven.com/p/bb56cd"
    ]
    assert [lesson["title"] for lesson in offerings.collect(props, now)[0]] == [
        "ML for Trading: From Data to AI Agents"
    ]


def test_an_old_session_is_not_advertised_and_the_newest_come_first():
    # 中文说明
    # 如果某场课的页面还在推销一个后来已经办完的班次，那么推荐这场课比什么都不推荐更糟。
    """A session whose page sells a cohort that has since run is worse than silence."""
    props = _free_props(
        [
            _free("aaaaaa", "Trading Research Workflow", "2026-01-05T16:00:00Z"),
            _free("bbbbbb", "ML Trading Costs", "2026-11-04T16:00:00Z"),
            _free("cccccc", "ML Trading Labels", "2026-11-18T16:00:00Z"),
            _free("dddddd", "ML Trading Backtests", "2026-11-25T16:00:00Z"),
            _free("eeeeee", "ML Trading Features", "2026-10-28T16:00:00Z"),
        ]
    )
    now = datetime(2026, 12, 2, tzinfo=UTC)

    recent = offerings.recent_lessons(props, now)
    assert [r["url"].rsplit("/", 1)[-1] for r in recent] == ["dddddd", "cccccc", "bbbbbb"]
    assert all("aaaaaa" not in r["url"] for r in recent), "a January session is stale copy"


def test_the_lesson_series_is_excluded_from_the_recordings_line():
    # 中文说明
    # `RESEARCH_SERIES_ID` 指向系列课程的入口页，并非某个提供录像的场次。
    """`RESEARCH_SERIES_ID` is the series landing page, not a session with a recording."""
    props = _free_props(
        [_free(offerings.RESEARCH_SERIES_ID, "Build a Research Agent", "2026-11-20T16:00:00Z")]
    )
    assert offerings.recent_lessons(props, datetime(2026, 12, 2, tzinfo=UTC)) == []


def test_a_recording_renders_with_its_date_alone_and_its_own_placement_tag():
    # 中文说明
    # 已结束场次的具体开课时刻已无参考意义，点击录像也不等于报名。
    #
    # 录像的位置标签必须与直播场次的标签不同，否则两类点击都会归入同一个 `utm_content` 分组，无法分别统计。
    """A past session's clock time says nothing, and a recording click is not a signup.

    The placement tag has to differ from the live-session one, or the two kinds of
    click land in the same `utm_content` bucket and neither can be read.
    """
    props = _free_props([_free("bb56cd", "ML Trading Research Tools", "2026-11-25T16:00:00Z")])
    now = datetime(2026, 12, 2, tzinfo=UTC)

    rendered = offerings.render_all([], [], [], offerings.recent_lessons(props, now))

    assert "**Recent sessions**" in rendered
    assert "(Nov 25)" in rendered
    assert "11:00 AM ET" not in rendered
    assert "utm_content=readme_recording_bb56cd" in rendered


def test_a_theme_with_only_a_recording_still_renders_its_heading():
    # 中文说明
    # 如果一个主题下仅有一个已结束的场次，分组筛选器过去会把整个主题过滤掉。
    """The group filter dropped a theme whose only entry was a past session."""
    props = _free_props([_free("bb56cd", "ML Trading Research Tools", "2026-11-25T16:00:00Z")])
    now = datetime(2026, 12, 2, tzinfo=UTC)

    rendered = offerings.render_all([], [], [], offerings.recent_lessons(props, now))

    assert "### Machine Learning for Trading" in rendered
    assert "Nothing is on the calendar" not in rendered
