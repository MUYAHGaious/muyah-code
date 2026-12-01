"""While a reply streams: the user sees a tool call being written (not minutes of silence), and a reply that
repeats itself is stopped instead of running to the output limit."""

import json

from fakeserver import FakeOpenAI, reply
from test_agent_e2e import RecUI, make_app

from muyah_code.llm.client import LLMClient, repeated_block

LOOP = "  'Randy','Arianna','Vincent','Arielle','Russell','Arianna','Eugene','Arielle','Randy','Arianna',\n" \
       "  'Vincent','Arielle','Russell','Arianna','Eugene','Arielle','Randy','Arianna','Vincent','Arielle',\n"
START = "const firstNames = [\n  'James','Mary','Robert','Patricia','John','Jennifer',\n"
WRITE_TOOL = [{"type": "function", "function": {"name": "Write", "description": "write", "parameters": {
    "type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}}}}]


class ProgressUI(RecUI):
    def tool_progress(self, title, chars):
        self.events.append(("progress", title, chars))


def last_tool_message(request: dict) -> str:
    return [m for m in request["messages"] if m["role"] == "tool"][-1]["content"]


# ------------------------------------------------------------------ a tool call being written is visible

def test_the_client_reports_a_tool_call_as_it_arrives():
    seen = []
    args = {"file_path": "big.py", "content": "x = 1\n" * 200}
    with FakeOpenAI([reply("", [{"name": "Write", "arguments": args}])]) as srv:
        LLMClient(srv.url, "fake-model").chat([{"role": "user", "content": "go"}], tools=WRITE_TOOL,
                                             on_tool_call=lambda name, so_far, added: seen.append((name, len(so_far), added)))
    assert len(seen) >= 2 and all(name == "Write" for name, _, _ in seen)
    assert [n for _, n, _ in seen] == sorted(n for _, n, _ in seen)         # it only grows
    assert seen[-1][1] == len(json.dumps(args)) and sum(added for _, _, added in seen) == seen[-1][1]


def test_the_user_sees_which_file_is_being_written_and_how_much(project):
    ui = ProgressUI()
    script = [reply("", [{"name": "Write", "arguments": {"file_path": "big.py", "content": "x = 1\n" * 200}}]),
              reply("Done.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project, ui=ui)
        app.run_prompt("write big.py")
    progress = [e for e in ui.events if e[0] == "progress"]
    assert progress and progress[-1][1] == "Write(big.py)" and progress[-1][2] > 1000
    # it is shown while the call is written, before the tool runs
    assert ui.events.index(progress[0]) < ui.events.index(next(e for e in ui.events if e[0] == "start"))
    # and the live view's speed chart keeps moving: characters are counted although no text was shown
    counted = sum(e.get("chars", 0) for e in app.events.history if e["type"] == "llm_tokens")
    assert counted > 1000


def test_an_interrupted_request_is_closed_even_while_the_server_is_silent():
    """colibri sends only empty keep-alives while it writes a tool call. After Ctrl+C the abandoned request
    used to stay open until the server finished, so the engine kept generating and the next prompt waited."""
    import threading
    import time

    import pytest

    from muyah_code.agent.loop import interruptible_call

    with FakeOpenAI([reply("too late", keepalives=120)]) as srv:              # 6 seconds of keep-alives
        cancel = threading.Event()
        threading.Timer(0.4, cancel.set).start()
        client = LLMClient(srv.url, "fake-model")
        with pytest.raises(KeyboardInterrupt):
            interruptible_call(client.chat, [{"role": "user", "content": "go"}], cancel=cancel)
        deadline = time.time() + 2.5
        while time.time() < deadline and not srv.disconnected:
            time.sleep(0.05)
        assert srv.disconnected, "the abandoned request was still being read 2.5 s after the interrupt"


# ------------------------------------------------------------------ a reply that repeats itself

def test_repeated_block_finds_a_loop_and_leaves_normal_text_alone():
    assert repeated_block(START + LOOP * 12) == len(LOOP)
    assert repeated_block("\n" * 2000) > 0                       # endless blank lines are a loop too
    code = "".join(f"def function_{i}(value):\n    return value * {i} + offset_{i}\n\n" for i in range(120))
    assert repeated_block(code) == 0                             # similar lines, never the same
    assert repeated_block("=" * 300 + "\nTitle\n" + "-" * 300) == 0
    assert repeated_block(START + LOOP * 3) == 0                 # a few copies are not a loop yet
    assert repeated_block("") == 0


def test_repeated_block_sees_through_a_shorter_pattern_inside_the_loop():
    """The real reply: eight names in a cycle, ten to a line, cut in the middle of a line. Its last characters
    also occur a few names earlier, which is not the period of the text; the first version looked only there."""
    names = ["'Randy'", "'Arianna'", "'Vincent'", "'Arielle'", "'Russell'", "'Arianna'", "'Eugene'", "'Arielle'"]
    stream = "".join("  " + ",".join(names[(row * 10 + i) % 8] for i in range(10)) + ",\n" for row in range(40))
    assert all(repeated_block(stream[:len(stream) - cut]) > 0 for cut in range(0, 120, 7))
    assert repeated_block(stream[:900]) == 0                     # two copies of the four lines: not a loop yet


def test_a_text_reply_that_loops_is_stopped_early():
    looping = "Let me check that again.\n" * 400
    with FakeOpenAI([reply(looping)]) as srv:
        answer = LLMClient(srv.url, "fake-model").chat([{"role": "user", "content": "go"}])
    assert answer.repeated and answer.finish_reason == "length"
    assert len(answer.content) < len(looping) / 2


def test_the_repeat_guard_can_be_switched_off():
    looping = "Let me check that again.\n" * 400
    with FakeOpenAI([reply(looping)]) as srv:
        answer = LLMClient(srv.url, "fake-model", repeat_guard=False).chat([{"role": "user", "content": "go"}])
    assert not answer.repeated and len(answer.content) == len(looping.strip())


def test_a_write_that_loops_is_stopped_and_keeps_one_copy(project):
    """The real case: a list of names, then the same lines over and over until the output limit."""
    content = START + LOOP * 40
    script = [
        reply("Writing it.", [{"name": "Write", "arguments": {"file_path": "gen.js", "content": content}}]),
        reply("", [{"name": "Write", "arguments": {"file_path": "gen.js", "append": True, "content": "];\n"}}]),
        reply("gen.js is written."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        res = app.run_prompt("write gen.js")
        told = last_tool_message(srv.requests[1])
    assert res.status == "ok"
    saved = (project / "gen.js").read_text()
    assert saved == START + LOOP + "];\n"                         # one copy of the repeated lines, then the rest
    assert "repeating" in told and "INCOMPLETE" in told and "append=true" in told
    assert "output limit" not in told                            # the reason given is the real one
    assert [e for e in app.ui.events if e[0] == "warn" and "repeating" in e[1]]


def test_a_text_loop_is_answered_with_a_clear_instruction(project):
    with FakeOpenAI([reply("I will now look at the file.\n" * 300), reply("Here is the answer.")]) as srv:
        app = make_app(srv, project)
        res = app.run_prompt("explain")
        nudge = srv.requests[1]["messages"][-1]["content"]
    assert res.text == "Here is the answer."
    assert "repeating" in nudge and "Continue exactly where you stopped" not in nudge


def test_the_status_line_names_the_call_being_written_and_counts_it():
    """A long file used to look like minutes of "Thinking": people interrupted work that was going fine."""
    import io

    from rich.console import Console

    from muyah_code.ui.terminal import TerminalUI

    def screen(ui):
        shown = io.StringIO()
        Console(file=shown, width=110, color_system=None).print(ui._StatsRenderable(ui))
        return shown.getvalue()

    ui = TerminalUI(Console(file=io.StringIO(), width=110))
    ui.animate = False
    ui.assistant_start()
    assert "Writing Write(" not in screen(ui)
    ui.tool_progress("Write(src/app.py)", 1200)
    ui.tool_progress("Write(src/app.py)", 3240)
    line = screen(ui)
    assert "Writing Write(src/app.py)" in line and "3,240 chars" in line
    assert ui._turn_chars == 3240                         # the turn's token counter moves with it
    ui.assistant_end()
    assert "Writing Write(" not in screen(ui)             # the call is complete: the tool's own line takes over
