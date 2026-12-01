"""Replies cut off by the output limit: nothing broken is sent back to the server, the part of a file that
arrived is kept, and the rest follows in parts."""

import json

from fakeserver import FakeOpenAI, reply
from test_agent_e2e import RecUI, make_app

from muyah_code.llm.client import LLMClient, salvage_arguments
from muyah_code.ui.base import PermissionReply

FULL = "".join(f"line {i}\n" for i in range(1, 41))
FIRST_25 = "".join(f"line {i}\n" for i in range(1, 26))
REST = "".join(f"line {i}\n" for i in range(26, 41))


def cut(arguments: dict, at: str) -> str:
    """A tool call's arguments as JSON, stopped right before `at`: what the output limit leaves of them."""
    text = json.dumps(arguments)
    return text[:text.index(json.dumps(at)[1:-1])]


def last_tool_message(request: dict) -> str:
    return [m for m in request["messages"] if m["role"] == "tool"][-1]["content"]


# ------------------------------------------------------------------ nothing broken goes back to the server

def test_a_saved_conversation_with_a_cut_off_call_can_still_be_sent():
    broken = '{"file_path":"gen.js","content":"const a = 1;\\nconst names = ['
    history = [
        {"role": "user", "content": "write gen.js"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "Write", "arguments": broken}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Error: could not parse your call to Write."},
        {"role": "user", "content": "continue"},
    ]
    with FakeOpenAI([reply("ok")]) as srv:
        answer = LLMClient(srv.url, "fake-model", max_retries=0).chat(history)
        sent = srv.requests[0]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert answer.content == "ok" and not srv.rejected
    assert json.loads(sent)["file_path"] == "gen.js"       # it still says which file the call was about
    assert "const a = 1" not in sent                       # the half-written content is not carried along
    assert history[1]["tool_calls"][0]["function"]["arguments"] == broken   # the stored conversation is untouched


def test_a_call_with_broken_arguments_is_stored_as_valid_json(project):
    script = [reply("", [{"name": "Read", "arguments": '{"file_path": "x.py"'}]), reply("x.py does not exist.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("read x.py")
    stored = [tc["function"]["arguments"] for m in app.agent.messages for tc in m.get("tool_calls") or []]
    assert stored and all(isinstance(json.loads(a), dict) for a in stored)


def test_salvage_recovers_complete_fields_and_the_unfinished_text():
    fields, unfinished = salvage_arguments('{"file_path":"a.py","append":true,"content":"x = 1\\ny = \\"two')
    assert fields == {"file_path": "a.py", "append": True, "content": 'x = 1\ny = "two'}
    assert unfinished == "content"


def test_salvage_drops_an_escape_the_cut_left_half_written():
    for tail in ("\\", "\\u00", "\\ud83d", "\\ud83d\\ude"):
        fields, unfinished = salvage_arguments('{"content":"ab' + tail)
        assert (fields, unfinished) == ({"content": "ab"}, "content"), tail


def test_salvage_of_complete_or_unusable_arguments():
    assert salvage_arguments('{"a": 1, "b": "x"}') == ({"a": 1, "b": "x"}, None)
    assert salvage_arguments('{"file_path":"a.py","limit":12') == ({"file_path": "a.py"}, None)  # 12 of 120?
    assert salvage_arguments('{"file_pa') == ({}, None)
    assert salvage_arguments("not json") == ({}, None)
    assert salvage_arguments("") == ({}, None)


# ------------------------------------------------------------------ the part that arrived is kept

def test_cut_off_write_keeps_the_lines_that_arrived_and_the_rest_is_appended(project):
    script = [
        reply("Writing it.", [{"name": "Write", "arguments": cut({"file_path": "big.txt", "content": FULL},
                                                                 at="ne 26\n")}], finish="length"),
        reply("", [{"name": "Write", "arguments": {"file_path": "big.txt", "append": True, "content": REST}}]),
        reply("big.txt is written."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        res = app.run_prompt("write big.txt with 40 lines")
        told = last_tool_message(srv.requests[1])
        sent = [m for m in srv.requests[1]["messages"] if m.get("tool_calls")][-1]["tool_calls"][0]
    assert res.status == "ok" and not srv.rejected
    assert (project / "big.txt").read_text() == FULL
    # the model is told what was saved, where the file stops, and how to go on
    assert "INCOMPLETE" in told and "25 lines" in told and "line 25" in told and "append=true" in told
    # the conversation shows the call as it was carried out: the lines that were saved
    assert json.loads(sent["function"]["arguments"]) == {"file_path": "big.txt", "content": FIRST_25}
    # and the user sees what happened
    assert [e for e in app.ui.events if e[0] == "warn" and "output limit" in e[1] and "25 lines" in e[1]]


def test_cut_off_append_adds_the_lines_that_arrived(project):
    part = {"file_path": "big.txt", "append": True, "content": "line 3\nline 4\nline 5\n"}
    script = [
        reply("", [{"name": "Write", "arguments": {"file_path": "big.txt", "content": "line 1\nline 2\n"}}]),
        reply("", [{"name": "Write", "arguments": cut(part, at="ne 5")}], finish="length"),
        reply("", [{"name": "Write", "arguments": {"file_path": "big.txt", "append": True, "content": "line 5\n"}}]),
        reply("Done."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        res = app.run_prompt("write big.txt")
        told = last_tool_message(srv.requests[2])
    assert res.status == "ok"
    assert (project / "big.txt").read_text() == "line 1\nline 2\nline 3\nline 4\nline 5\n"
    assert "INCOMPLETE" in told and "line 4" in told


def test_cut_off_write_never_replaces_a_file_that_exists(project):
    (project / "big.txt").write_text("the user's file\n")
    script = [
        reply("", [{"name": "Read", "arguments": {"file_path": "big.txt"}}]),
        reply("", [{"name": "Write", "arguments": cut({"file_path": "big.txt", "content": FULL}, at="ne 26\n")}],
              finish="length"),
        reply("I will send it in parts."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("rewrite big.txt")
        told = last_tool_message(srv.requests[2])
    assert (project / "big.txt").read_text() == "the user's file\n"
    # the file is untouched, and the lines that arrived are kept so they need not be written again
    assert "already exists" in told and "nothing is written yet" in told and "KEPT-1" in told and "append=true" in told


def test_cut_off_write_still_needs_permission(project):
    script = [
        reply("", [{"name": "Write", "arguments": cut({"file_path": "big.txt", "content": FULL}, at="ne 26\n")}],
              finish="length"),
        reply("Understood."),
    ]
    ui = RecUI(answers=[PermissionReply("no", "not this file")])
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project, ui=ui, mode="default")
        app.run_prompt("write big.txt")
        told = last_tool_message(srv.requests[1])
    assert [e for e in ui.events if e[0] == "ask"]
    assert not (project / "big.txt").exists()
    assert "rejected" in told and "INCOMPLETE" not in told
    assert not [e for e in ui.events if e[0] == "warn" and "were kept" in e[1]]   # nothing was kept: no such claim


def test_broken_arguments_are_not_run_unless_the_output_limit_was_hit(project):
    half = cut({"file_path": "big.txt", "content": FULL}, at="ne 26\n")
    with FakeOpenAI([reply("", [{"name": "Write", "arguments": half}]), reply("Sorry.")]) as srv:
        app = make_app(srv, project)
        app.run_prompt("write big.txt")
        told = last_tool_message(srv.requests[1])
    assert not (project / "big.txt").exists()
    assert "could not parse" in told


def test_cut_off_write_of_one_endless_line_saves_nothing(project):
    script = [
        reply("", [{"name": "Write", "arguments": cut({"file_path": "data.js", "content": "x" * 900 + "END"},
                                                      at="END")}], finish="length"),
        reply("I will use shorter lines."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("write data.js")
        told = last_tool_message(srv.requests[1])
    assert not (project / "data.js").exists()
    assert "Nothing was saved" in told and "shorter lines" in told


def test_cut_off_write_stuck_repeating_the_same_lines_is_told_so(project):
    looping = "const names = [\n" + "  'Randy','Arianna',\n  'Vincent','Arielle',\n" * 12 + "  'Rand"
    script = [
        reply("", [{"name": "Write", "arguments": cut({"file_path": "gen.js", "content": looping + "END"},
                                                      at="END")}], finish="length"),
        reply("", [{"name": "Write", "arguments": {"file_path": "gen.js", "append": True, "content": "];\n"}}]),
        reply("Done."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("write gen.js")
        told = last_tool_message(srv.requests[1])
    assert "repeat" in told and "12 times" in told
    assert (project / "gen.js").read_text().endswith("'Vincent','Arielle',\n];\n")


# ------------------------------------------------------------------ the content arrived, the file name did not

def test_content_that_arrived_before_its_file_name_is_kept_and_only_the_name_is_asked_for(project):
    """llama.cpp with Qwen writes Write's arguments as content, file_path, append. Cut off, the name never
    arrives: three real replies (15 minutes) ended in "Nothing was saved" although all the content was there."""
    content_first = cut({"content": FULL, "file_path": "big.txt"}, at="ne 26\n")
    script = [
        reply("Writing it.", [{"name": "Write", "arguments": content_first}], finish="length"),
        reply("", [{"name": "Write", "arguments": {"content": "KEPT-1", "file_path": "big.txt"}}]),
        reply("", [{"name": "Write", "arguments": {"content": REST, "file_path": "big.txt", "append": True}}]),
        reply("big.txt is written."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        res = app.run_prompt("write big.txt with 40 lines")
        asked = last_tool_message(srv.requests[1])
        written = last_tool_message(srv.requests[2])
    assert res.status == "ok" and not srv.rejected
    assert "KEPT-1" in asked and "file_path" in asked and "25 lines" in asked and "line 25" in asked
    assert "INCOMPLETE" in written and "append=true" in written and "line 25" in written
    assert (project / "big.txt").read_text() == FULL
    # the 25 lines went through the conversation once, not twice
    assert json.dumps(srv.requests[3]["messages"]).count("line 12\\n") == 0


def test_kept_content_is_not_written_before_the_file_name_is_known(project):
    content_first = cut({"content": FULL, "file_path": "big.txt"}, at="ne 26\n")
    script = [reply("", [{"name": "Write", "arguments": content_first}], finish="length"), reply("I stop here.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("write big.txt")
    assert not list(project.glob("*.txt"))


def test_kept_content_can_be_appended_and_is_used_once(project):
    (project / "big.txt").write_text("line 0\n")
    content_first = cut({"content": FULL, "file_path": "big.txt", "append": True}, at="ne 4\n")
    script = [
        reply("", [{"name": "Read", "arguments": {"file_path": "big.txt"}}]),
        reply("", [{"name": "Write", "arguments": content_first}], finish="length"),
        reply("", [{"name": "Write", "arguments": {"content": "KEPT-1", "file_path": "big.txt", "append": True}}]),
        reply("", [{"name": "Write", "arguments": {"content": "KEPT-1", "file_path": "copy.txt"}}]),
        reply("Done."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("continue big.txt")
        second_use = last_tool_message(srv.requests[4])
    assert (project / "big.txt").read_text() == "line 0\nline 1\nline 2\nline 3\n"
    assert not (project / "copy.txt").exists()                   # never the literal word KEPT-1 in a file
    assert "KEPT-1" in second_use and "no longer" in second_use


def test_a_file_that_merely_starts_with_such_a_line_is_written_as_it_is(project):
    text = "KEPT-7\nis the name of a ticket, and this is a real note about it.\n"
    script = [reply("", [{"name": "Write", "arguments": {"file_path": "note.txt", "content": text}}]), reply("Done.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("write the note")
    assert (project / "note.txt").read_text() == text


def test_content_that_arrived_whole_before_a_cut_off_file_name_is_written_as_complete(project):
    whole = cut({"content": "a = 1\nb = 2\n", "file_path": "src/settings.py"}, at="ttings.py")
    script = [
        reply("", [{"name": "Write", "arguments": whole}], finish="length"),
        reply("", [{"name": "Write", "arguments": {"content": "KEPT-1", "file_path": "src/settings.py"}}]),
        reply("Done."),
    ]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("write settings")
        written = last_tool_message(srv.requests[2])
    assert (project / "src" / "settings.py").read_text() == "a = 1\nb = 2\n"
    assert "INCOMPLETE" not in written


# ------------------------------------------------------------------ nothing arrived at all

def test_reply_that_spent_its_limit_on_a_call_that_never_arrived_is_told_to_split(project):
    script = [reply("Let me write the script now.", finish="length", completion_tokens=4096),
              reply("OK, in parts.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("write the generator script")
        nudge = srv.requests[1]["messages"][-1]
    assert nudge["role"] == "user"
    assert "append=true" in nudge["content"] and "4096" in nudge["content"]
    assert "Continue exactly where you stopped" not in nudge["content"]


def test_long_answer_cut_off_is_continued_where_it_stopped(project):
    long_answer = " ".join(f"Point {i} is different from point {i - 1}." for i in range(1, 400))   # long, not a loop
    script = [reply(long_answer, finish="length", completion_tokens=4096), reply("the end.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project)
        app.run_prompt("explain everything")
        nudge = srv.requests[1]["messages"][-1]
    assert "Continue exactly where you stopped" in nudge["content"]
