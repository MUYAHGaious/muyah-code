"""A model takes the year its training ended for the present. In a real session in 2026 it searched the web for
"most common scams 2025" three times: the prompt carried the date as a bare line that nothing told it to use."""

import datetime as dt
import re

import pytest
from fakeserver import FakeOpenAI, reply
from test_agent_e2e import make_app

from muyah_code.agent import prompts
from muyah_code.tools import web

TODAY = dt.date(2026, 12, 1)


# ------------------------------------------------------------------ the prompt

def test_the_prompt_says_what_day_it_is_and_tells_the_model_to_use_this_year():
    line = prompts.today_line(TODAY)
    assert line.startswith("- Today: Tuesday, 1 December 2026 (2026-12-01).")
    assert "use 2026 in web searches" in line


@pytest.mark.parametrize("profile", ["full", "lean"])
def test_the_full_and_the_lean_prompt_both_carry_it(project, profile):
    with FakeOpenAI([reply("hi")]) as srv:
        app = make_app(srv, project, prompt_profile=profile)
        app.run_prompt("hello")
        app.shutdown()
    assert prompts.today_line(dt.date.today()) in srv.requests[0]["messages"][0]["content"]


# ------------------------------------------------------------------ every message from the user

def test_the_time_is_written_the_same_way_everywhere():
    plus = dt.timezone(dt.timedelta(hours=1))
    minus = dt.timezone(-dt.timedelta(hours=5, minutes=30))
    assert prompts.now_line(dt.datetime(2026, 12, 1, 14, 32, tzinfo=plus)) \
        == "<now>Tuesday 1 December 2026, 14:32 (UTC+01:00)</now>"
    assert prompts.now_line(dt.datetime(2027, 1, 3, 9, 5, tzinfo=minus)) \
        == "<now>Sunday 3 January 2027, 09:05 (UTC-05:30)</now>"


def test_every_message_from_the_user_carries_the_time_it_was_sent(project):
    with FakeOpenAI([reply("one"), reply("two")]) as srv:
        app = make_app(srv, project)
        app.run_prompt("first")
        app.run_prompt("second")
        title = app.session.title
        app.shutdown()
    sent = [m["content"] for m in srv.requests[1]["messages"] if m["role"] == "user"]
    stamp = r"\n\n<now>\w+ \d{1,2} \w+ " + str(dt.date.today().year)[:2] + r"\d\d, \d\d:\d\d \(UTC[+-]\d\d:\d\d\)</now>"
    assert re.fullmatch("first" + stamp, sent[0]) and re.fullmatch("second" + stamp, sent[1])
    # the time goes in the message, so the system prompt and the earlier messages stay as they were (prefix caching)
    assert srv.requests[0]["messages"][0] == srv.requests[1]["messages"][0]
    assert srv.requests[0]["messages"][1]["content"] == sent[0]
    assert title == "first"                                   # the session is named by what the user typed


def test_what_the_user_typed_can_be_told_from_what_was_added():
    assert prompts.typed_text("fix the bug\n\n<now>Tuesday 1 December 2026, 14:32 (UTC+01:00)</now>\n<lessons>x") \
        == "fix the bug"
    assert prompts.typed_text("an older session\n\n<lessons>\nx\n</lessons>") == "an older session"
    assert prompts.typed_text("nothing added") == "nothing added"


# ------------------------------------------------------------------ web search

@pytest.mark.parametrize("query, year", [
    ("most common scams people fall for 2025", 2025),            # the three searches from the real session
    ("top consumer scams statistics 2025 US UK Australia", 2025),
    ("best python web framework 2024", 2024),
])
def test_a_search_for_a_recent_past_year_is_told_what_year_it_is(query, year):
    note = web.stale_year_note(query, TODAY)
    assert "Today is 2026-12-01" in note and f"names {year}" in note and "search again with 2026" in note


@pytest.mark.parametrize("query", [
    "most common scams 2026",                  # the present year
    "scams 2025 compared with 2026",
    "most common scams",                       # no year
    "what caused the 2008 financial crisis",   # history, asked for on purpose
    "CVE-2025-1234 details",                   # a number that is not a year
    "pycharm 2025.1 release notes",
    "2025-06-01 cloud outage",
    "ubuntu 20.04 end of life",
])
def test_other_searches_get_no_note(query):
    assert web.stale_year_note(query, TODAY) == ""


def test_the_search_tool_adds_the_note_after_its_results(ctx, monkeypatch):
    class Search:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def text(self, query, max_results):
            return [{"title": "Scams of 2025", "href": "https://example.com/scams", "body": "A list."}]

    monkeypatch.setattr(web, "_ddgs", lambda: Search)
    monkeypatch.setattr(web, "_today", lambda: TODAY)
    tool = web.WebSearchTool()
    stale = tool.run({"query": "most common scams 2025"}, ctx).content
    assert stale.startswith("1. Scams of 2025") and stale.endswith("or without a year.)")
    assert "Today is" not in tool.run({"query": "most common scams"}, ctx).content


def test_a_search_that_fails_says_it_too_so_the_retry_is_not_the_same_stale_query(ctx, monkeypatch):
    class Down:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def text(self, query, max_results):
            raise TimeoutError("operation timed out")

    monkeypatch.setattr(web, "_ddgs", lambda: Down)
    monkeypatch.setattr(web, "_today", lambda: TODAY)
    with pytest.raises(web.ToolError) as failed:
        web.WebSearchTool().run({"query": "most common scams 2025"}, ctx)
    assert "Search failed: TimeoutError" in str(failed.value) and "search again with 2026" in str(failed.value)
