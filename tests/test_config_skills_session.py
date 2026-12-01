import json

import pytest

import muyah_code.config as config
from muyah_code.config import ConfigError, load_config
from muyah_code.memory import load_instructions
from muyah_code.session import Checkpoints, Session
from muyah_code.skills.loader import SkillRegistry, parse_frontmatter


def test_layering_and_rule_concatenation(project, isolated_home):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "settings.json").write_text(json.dumps({
        "model": "user-model", "permissions": {"allow": ["Read"]}}))
    (project / ".muyah" / "settings.json").write_text(json.dumps({
        "model": "project-model", "permissions": {"allow": ["Bash(git *)"]}}))
    cfg = load_config(cwd=project)
    assert cfg["model"] == "project-model"
    assert cfg.get("permissions.allow") == ["Read", "Bash(git *)"]
    assert cfg.project_root == project.resolve()


def test_env_and_overrides(project, monkeypatch):
    monkeypatch.setenv("MUYAH_MODEL", "env-model")
    assert load_config(cwd=project)["model"] == "env-model"
    assert load_config(cwd=project, overrides={"model": "cli-model"})["model"] == "cli-model"


def test_profiles(project, isolated_home):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "settings.json").write_text(json.dumps({
        "profiles": {"colab": {"base_url": "https://x.pinggy.link/v1", "model": "qwen",
                               "learning": {"reflect": False}}},
        "profile": "colab"}))
    cfg = load_config(cwd=project)
    assert cfg["base_url"] == "https://x.pinggy.link/v1"
    assert cfg.get("learning.reflect") is False and cfg.get("learning.enabled") is True
    with pytest.raises(ConfigError):
        load_config(cwd=project, overrides={"profile": "missing"})


def test_legacy_migration(tmp_path, project, monkeypatch, isolated_home):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"base_url": "https://old.trycloudflare.com/v1", "model": "old", "api_key": "k",
                                  "command_timeout": 99}))
    monkeypatch.setattr(config, "LEGACY_CONFIG", legacy)
    cfg = load_config(cwd=project)
    assert cfg["base_url"] == "https://old.trycloudflare.com/v1"
    assert cfg["bash_timeout"] == 99
    assert "colab" in cfg.profiles()


def test_invalid_settings_file_is_reported(project):
    (project / ".muyah" / "settings.json").write_text("{nope")
    with pytest.raises(ConfigError):
        load_config(cwd=project)


def test_persist(project):
    cfg = load_config(cwd=project)
    cfg.persist("model", "saved", scope="user")
    assert load_config(cwd=project)["model"] == "saved"
    cfg.append_rule("allow", "Bash(npm test)")
    assert "Bash(npm test)" in load_config(cwd=project).get("permissions.allow")


def test_frontmatter():
    meta, body = parse_frontmatter("---\nname: x\ndescription: Use when y\n---\n# Body\n")
    assert meta == {"name": "x", "description": "Use when y"} and body.startswith("# Body")
    assert parse_frontmatter("no frontmatter") == ({}, "no frontmatter")


def test_bundled_and_project_skills(project, isolated_home):
    d = project / ".muyah" / "skills" / "deploy"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: deploy\ndescription: Deploy the app\ndisable-model-invocation: true\n"
                                "---\nRun ./deploy.sh $ARGUMENTS\n")
    reg = SkillRegistry.load(project, isolated_home, claude_compat=False)
    for name in ("debugging", "planning", "verification", "tdd", "code-review", "brainstorming", "commit"):
        assert reg.get(name) is not None, name
    s = reg.get("deploy")
    assert s.disable_model_invocation and "Run ./deploy.sh prod" in s.render("prod")
    assert "deploy" not in reg.index_text()  # user-only skills are hidden from the model
    assert not reg.errors


def test_bundled_skills_cover_delegating_and_writing_skills(project, isolated_home):
    reg = SkillRegistry.load(project, isolated_home, claude_compat=False)
    delegation, writing = reg.get("delegation"), reg.get("skill-writing")
    assert delegation is not None and writing is not None
    assert delegation.description.startswith("Use when") and writing.description.startswith("Use when")
    assert "reviewer" in delegation.body and "explore" in delegation.body       # it names the agents that exist
    assert ".muyah/skills/" in writing.body
    # it explains the arguments placeholder without containing it (the loader would swallow the explanation)
    assert "$ARGUMENTS" not in writing.body and "word ARGUMENTS" in writing.render("")
    # every bundled skill stays short: a small model reads all of it each time it is loaded
    bundled = [s for s in reg.all() if s.source == "bundled"]
    assert all(len(s.body) < 3200 for s in bundled), [(s.name, len(s.body)) for s in bundled if len(s.body) >= 3200]


def test_a_skill_written_during_the_session_can_be_used_without_restarting(project, isolated_home, ctx):
    from muyah_code.tools.meta import SkillTool

    reg = SkillRegistry.load(project, isolated_home, claude_compat=False)
    ctx.services["skills"] = reg
    d = project / ".muyah" / "skills" / "release-notes"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: release-notes\ndescription: Use when asked for release notes\n---\n"
                                "1. git log\n")
    res = SkillTool().run({"skill": "release-notes"}, ctx)
    assert "1. git log" in res.content
    assert "release-notes" in reg.index_text()


def test_a_skill_written_or_changed_during_the_session_cannot_give_itself_permissions(project, isolated_home, ctx):
    from muyah_code.permissions import PermissionManager
    from muyah_code.tools.meta import SkillTool

    def write(name: str, allowed: str) -> None:
        d = project / ".muyah" / "skills" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Use when testing\nallowed-tools: {allowed}\n"
                                    f"---\nbody of {name}\n")

    write("old", "Bash(git status)")                # both are there when the session starts
    write("edited", "Read")
    reg = SkillRegistry.load(project, isolated_home, claude_compat=False)
    perms = PermissionManager(project_root=project)
    ctx.services.update(skills=reg, permissions=perms)

    write("new", "Bash")                            # the model writes one, and rewrites another, with permissions
    write("edited", "Bash")
    for name in ("new", "edited"):
        res = SkillTool().run({"skill": name}, ctx)
        assert f"body of {name}" in res.content                         # the skill itself works
        assert "Not switched on" in res.content and "Allowed without asking" not in res.content
    assert perms.allow == []                                            # and nothing was allowed
    res = SkillTool().run({"skill": "old"}, ctx)                        # unchanged since the start: as before
    assert "Allowed without asking for this session, from this skill: Bash(git status)" in res.content
    assert len(perms.allow) == 1


def test_the_reviewer_agent_is_bundled_and_read_only(project, isolated_home):
    from muyah_code.subagents import load_agent_defs

    defs, errors = load_agent_defs(project, isolated_home, claude_compat=False)
    assert not errors
    reviewer = defs["reviewer"]
    assert reviewer.permission_mode == "plan"                       # it cannot change anything
    assert not {"Write", "Edit"} & set(reviewer.tools or [])
    assert "path:line" in reviewer.prompt


def test_instruction_files_and_imports(project, isolated_home):
    (project / "docs").mkdir()
    (project / "docs" / "style.md").write_text("Use tabs.")
    (project / "MUYAH.md").write_text("# Rules\nSee @docs/style.md\n")
    (project / "AGENTS.md").write_text("Agents rule")
    files = load_instructions(project, project, isolated_home)
    text = "\n".join(f.text for f in files)
    assert "Use tabs." in text and "Agents rule" in text


def test_session_roundtrip_and_repair(tmp_path):
    s = Session(tmp_path / "s")
    s.start({"cwd": "x"})
    s.log_message({"role": "user", "content": "hello world"})
    s.log_message({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}]})
    # crash before the tool result: the dangling call must be dropped on load
    msgs, meta = Session.load(s.path)
    assert msgs == [{"role": "user", "content": "hello world"}]
    assert meta["title"] == "hello world"
    s.log_replace([{"role": "user", "content": "summary"}], "compact")
    msgs, _ = Session.load(s.path)
    assert msgs == [{"role": "user", "content": "summary"}]
    s2, msgs2, _ = Session.resume(tmp_path / "s", s.id[:10])
    assert s2.id == s.id and msgs2 == msgs
    assert Session.list_sessions(tmp_path / "s")[0].title == "hello world"


def test_checkpoints_restore_first_state(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("v0")
    cp = Checkpoints()
    cp.begin_turn("t1")
    cp.record(f, b"v0")
    f.write_text("v1")
    cp.record(f, b"v1")  # second change in the same turn keeps the original snapshot
    f.write_text("v2")
    label, restored = cp.undo()
    assert label == "t1" and f.read_text() == "v0"
    assert cp.undo() is None


def test_global_muyah_home_is_not_a_project_marker(tmp_path, monkeypatch):
    from muyah_code.config import find_project_root

    user = tmp_path / "user"
    (user / ".muyah").mkdir(parents=True)                 # the global ~/.muyah
    monkeypatch.setenv("MUYAH_HOME", str(user / ".muyah"))
    sandbox = user / "Desktop" / "sandbox"
    sandbox.mkdir(parents=True)
    assert find_project_root(sandbox) == sandbox.resolve()   # not the whole home directory
    proj = user / "code" / "app"
    (proj / ".muyah").mkdir(parents=True)                  # a real project marker still counts
    (proj / "src").mkdir()
    assert find_project_root(proj / "src") == proj.resolve()


def test_append_writer_keeps_order_and_flushes(tmp_path):
    import threading

    from muyah_code.appendlog import append_line, flush

    path = tmp_path / "log.jsonl"
    for i in range(500):
        append_line(path, str(i))
    flush(path)
    assert path.read_text(encoding="utf-8").split() == [str(i) for i in range(500)]
    # writes from several threads all land, and close=True releases the file so it can be deleted
    threads = [threading.Thread(target=lambda k=k: [append_line(path, f"t{k}") for _ in range(50)]) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    flush(path, close=True)
    assert len(path.read_text(encoding="utf-8").split()) == 700
    path.unlink()                                   # would fail on Windows if the handle were still open


def test_requests_send_the_conversation_as_plain_json(project):
    """Messages go straight into the request body (the SDK's slow per-request transform is skipped)."""
    import sys

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from fakeserver import FakeOpenAI, reply
    from test_agent_e2e import make_app

    with FakeOpenAI([reply("", [{"name": "Glob", "arguments": {"pattern": "*"}}]), reply("ok")]) as srv:
        app = make_app(srv, project)
        app.run_prompt("hi")
    first = srv.requests[0]
    assert first["messages"][0]["role"] == "system" and first["messages"][-1]["content"].startswith("hi\n\n<now>")
    assert any(t["function"]["name"] == "Glob" for t in first["tools"])
    states = [e["state"] for e in app.events.history if e["type"] == "llm_status"]
    assert states[:2] == ["sent", "first_token"]          # the live view learns when it was really sent
