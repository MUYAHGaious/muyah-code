"""Tool output too long for the conversation: the whole of it is kept in a file the model can read, and a big
file is read page by page, instead of the middle being cut out and lost."""

import os
import sys
import time

from fakeserver import FakeOpenAI, reply
from test_agent_e2e import make_app

from muyah_code.tools.base import OutputStore, Tool, ToolResult
from muyah_code.tools.fs import ReadTool
from muyah_code.tools.registry import ToolRegistry


class Noisy(Tool):
    name = "Noisy"

    def run(self, args, ctx):
        return ToolResult("\n".join(f"line {i}: {'x' * 60}" for i in range(1, 1001)))


def test_long_output_is_saved_whole_and_the_preview_says_where(ctx, tmp_path):
    ctx.services["outputs"] = OutputStore(tmp_path / "outputs")
    res = ToolRegistry([Noisy()]).execute(Noisy(), {}, ctx, max_chars=3000)
    assert len(res.content) < 3600 and "line 1:" in res.content and "line 1000:" in res.content
    saved = next((tmp_path / "outputs").glob("*Noisy*.txt"))
    assert str(saved) in res.content and "Read" in res.content         # the model is told where the rest is
    assert saved.read_text(encoding="utf-8").count("\n") == 999          # nothing was lost


def test_short_output_is_not_saved(ctx, tmp_path):
    class Quiet(Tool):
        name = "Quiet"

        def run(self, args, ctx):
            return ToolResult("ok")

    ctx.services["outputs"] = OutputStore(tmp_path / "outputs")
    res = ToolRegistry([Quiet()]).execute(Quiet(), {}, ctx, max_chars=3000)
    assert res.content == "ok" and not (tmp_path / "outputs").exists()


def test_without_a_store_long_output_is_still_shortened(ctx):
    res = ToolRegistry([Noisy()]).execute(Noisy(), {}, ctx, max_chars=3000)
    assert len(res.content) < 3300 and "omitted" in res.content


def test_old_saved_outputs_are_removed(tmp_path):
    store = OutputStore(tmp_path / "outputs", keep_days=7)
    old = store.save("Bash", "old output")
    week_ago = time.time() - 8 * 86400
    os.utime(old, (week_ago, week_ago))
    fresh = store.save("Bash", "fresh output")
    store.prune()
    assert not old.exists() and fresh.exists()


def test_read_gives_whole_lines_that_fit_and_says_how_to_get_the_rest(ctx, project):
    (project / "big.py").write_text("".join(f"value_{i} = {i}  # {'c' * 50}\n" for i in range(1, 501)))
    ctx.max_output_chars = 3000
    res = ReadTool().run({"file_path": "big.py"}, ctx)
    assert len(res.content) <= 3000
    assert "omitted" not in res.content                                  # no hole in the middle
    last = [ln for ln in res.content.splitlines() if "\tvalue_" in ln][-1]
    shown = int(last.split("\t")[0])
    assert 20 < shown < 500 and f"Showing lines 1-{shown} of 500" in res.content
    more = ReadTool().run({"file_path": "big.py", "offset": shown + 1}, ctx)
    assert f"{shown + 1:>6}\tvalue_{shown + 1} = " in more.content       # the next page starts where this one ended


def test_command_output_too_long_for_the_window_can_be_read_back(project, isolated_home):
    command = f'"{sys.executable}" -c "print(chr(10).join(str(i) * 20 for i in range(3000)))"'
    script = [reply("", [{"name": "Bash", "arguments": {"command": command}}]), reply("Seen.")]
    with FakeOpenAI(script) as srv:
        app = make_app(srv, project, max_tool_output_chars=4000)
        app.run_prompt("run it")
        told = [m for m in srv.requests[1]["messages"] if m["role"] == "tool"][-1]["content"]
    saved = list((isolated_home / "outputs").glob("*Bash*.txt"))
    assert len(saved) == 1 and str(saved[0]) in told
    assert "2999" * 20 in saved[0].read_text(encoding="utf-8")           # the full output is on disk
    assert len(told) < 5200
