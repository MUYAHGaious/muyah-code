"""Things that wasted hours of model time in real use: a guessed context window nobody was told about,
failures retried four times, replies longer than one reply can hold, and no way to pass a server its own settings."""

import json

import pytest
from fakeserver import FakeOpenAI, error, reply
from test_agent_e2e import make_app

from muyah_code.cli import main
from muyah_code.llm.client import LLMClient, LLMError

UNKNOWN = [{"id": "mystery-model", "object": "model"}]      # a server that does not say how big its window is


def warnings(app) -> list[str]:
    return [e[1] for e in app.ui.events if e[0] == "warn"]


# ------------------------------------------------------------------ the context window is a guess

def test_a_guessed_context_window_is_said_out_loud_once(project):
    with FakeOpenAI([reply("hi"), reply("again")], models=UNKNOWN) as srv:
        app = make_app(srv, project, model="mystery-model")
        assert app.window_source == "default"
        app.run_prompt("hello")
        app.run_prompt("hello again")
    said = [w for w in warnings(app) if "context window" in w]
    assert len(said) == 1
    assert "16,384" in said[0] and "muyah config set context_window" in said[0]


def test_a_known_context_window_needs_no_warning(project):
    with FakeOpenAI([reply("hi")]) as srv:                     # this one reports max_model_len
        app = make_app(srv, project)
        app.run_prompt("hello")
    assert app.window_source == "server"
    assert not [w for w in warnings(app) if "context window" in w]


def test_connect_says_when_the_context_window_will_be_a_guess(project, monkeypatch, capsys):
    monkeypatch.chdir(project)
    with FakeOpenAI([reply("PONG")], models=UNKNOWN) as srv:
        assert main(["connect", srv.url, "--name", "big"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "16,384" in out and "--context-window" in out


def test_connect_with_a_context_window_has_nothing_to_warn_about(project, monkeypatch, capsys):
    monkeypatch.chdir(project)
    with FakeOpenAI([reply("PONG")], models=UNKNOWN) as srv:
        assert main(["connect", srv.url, "--name", "big", "--context-window", "131072"]) == 0
    assert "16,384" not in capsys.readouterr().out


def test_context_use_shown_to_the_user_is_the_number_compaction_acts_on(project):
    """/status counted the full tool list in lean mode (6 tools are really sent), and the live view left the
    tool list out altogether: two different figures, neither the one that starts a compaction."""
    with FakeOpenAI([reply("hi")]) as srv:
        app = make_app(srv, project, prompt_profile="lean")
        app.run_prompt("hello")
    agent = app.agent
    real = app.context.count(agent.messages, agent.registry.schemas())
    assert app.context_usage()[0] == real
    shown = [e for e in app.events.history if e["type"] == "context"][-1]
    assert shown["used"] == real
    assert abs(sum(shown["parts"].values()) - real) <= 3       # the bar's parts add up to the total


# ------------------------------------------------------------------ retries that cannot help

@pytest.mark.parametrize("status, message", [
    (524, "A timeout occurred"),                 # the tunnel gave up after 100 silent seconds: it will again
    (500, "Internal error while handling the request"),
])
def test_slow_or_repeatable_failures_are_retried_once_not_three_times(status, message, monkeypatch):
    monkeypatch.setattr("muyah_code.llm.client.time.sleep", lambda s: None)
    with FakeOpenAI([error(status, message)] * 6) as srv:
        with pytest.raises(LLMError):
            LLMClient(srv.url, "fake-model").chat([{"role": "user", "content": "hi"}])
        assert len(srv.requests) == 2


def test_a_busy_server_is_still_retried_three_times(monkeypatch):
    monkeypatch.setattr("muyah_code.llm.client.time.sleep", lambda s: None)
    with FakeOpenAI([error(503, "Service unavailable")] * 3 + [reply("ok")]) as srv:
        answer = LLMClient(srv.url, "fake-model").chat([{"role": "user", "content": "hi"}])
        assert answer.content == "ok" and len(srv.requests) == 4


@pytest.mark.parametrize("status, page, expected", [
    (530, "<!DOCTYPE html><html class=\"no-js\" lang=\"en-US\"><head><title>Origin DNS error</title>", "tunnel"),
    (502, "<!doctype html>\n<!--[if lt IE 7]> <html class=\"no-js ie6 oldie\" lang=\"en-US\"> <![endif]-->", "server"),
])
def test_a_proxy_error_page_is_explained_instead_of_shown_as_html(status, page, expected, monkeypatch):
    monkeypatch.setattr("muyah_code.llm.client.time.sleep", lambda s: None)
    with FakeOpenAI([error(status, page)] * 6) as srv, pytest.raises(LLMError) as failure:
        LLMClient(srv.url, "fake-model").chat([{"role": "user", "content": "hi"}])
    message = str(failure.value)
    assert f"HTTP {status}" in message and expected in message
    assert "<" not in message and "DOCTYPE" not in message.upper()


# ------------------------------------------------------------------ Git Bash paths on Windows

def test_git_bash_paths_are_understood():
    """The model writes /tmp/x.js with a Bash command, then reads /tmp/x.js with the file tools. On Windows
    that became C:\\tmp\\x.js, which does not exist."""
    from muyah_code.tools.base import from_git_bash

    temp = r"C:\Users\me\AppData\Local\Temp"
    assert from_git_bash("/tmp/gen_reviews.js", temp) == temp + "/gen_reviews.js"
    assert from_git_bash("/tmp", temp) == temp
    assert from_git_bash("/c/Users/me/project/app.py", temp) == "C:/Users/me/project/app.py"
    assert from_git_bash("/d", temp) == "D:/"
    assert from_git_bash("/usr/bin/python", temp) is None          # not a drive, not /tmp: left alone
    assert from_git_bash("src/app.py", temp) is None and from_git_bash("C:/x", temp) is None


@pytest.mark.skipif(__import__("os").name != "nt", reason="Git Bash paths only exist on Windows")
def test_file_tools_find_what_git_bash_wrote_to_tmp(ctx):
    import tempfile
    from pathlib import Path

    target = Path(tempfile.gettempdir()) / "muyah-test-git-bash-path.txt"
    target.write_text("hello")
    try:
        assert ctx.resolve("/tmp/muyah-test-git-bash-path.txt") == target.resolve()
        drive = str(target.resolve())[0].lower()
        posix = "/" + drive + str(target.resolve())[2:].replace("\\", "/")
        assert ctx.resolve(posix) == target.resolve()
    finally:
        target.unlink()


# ------------------------------------------------------------------ the model knows how much fits in a reply

def test_the_prompt_says_how_long_a_reply_can_be(project):
    with FakeOpenAI([reply("hi")]) as srv:
        app = make_app(srv, project, max_tokens=4096)
        app.run_prompt("hello")
        system = srv.requests[0]["messages"][0]["content"]
    assert "4,096 tokens" in system and "append=true" in system


# ------------------------------------------------------------------ settings only the server understands

def test_extra_body_settings_go_out_with_every_request(project):
    extra = {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
    with FakeOpenAI([reply("hi")]) as srv:
        app = make_app(srv, project, extra_body=extra)
        app.run_prompt("hello")
        sent = srv.requests[0]
    assert sent["top_k"] == 20 and sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["model"] == "fake-model" and json.dumps(sent["messages"])     # the request itself is untouched
