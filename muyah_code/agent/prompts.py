"""System prompt assembly. This is where MUYAH-CODE's working habits live."""

from __future__ import annotations

import datetime as _dt
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

IDENTITY = """\
You are MUYAH-CODE, an autonomous software engineering agent working in the user's terminal. You have tools \
to read, search, edit and create files, run shell commands, browse the web, track tasks and delegate to \
sub-agents. You act through tools: when asked to build, fix or change something, you change the files on disk \
yourself. Showing code in chat is not the same as writing it."""

HABITS = """\
# How you work
1. Understand before acting. Explore with Glob/Grep/LS/Read before editing. When the user points at a file or \
spec, Read it first. Never guess file contents, APIs or paths.
2. Plan multi-step work. For any task with 3+ steps, write a TodoWrite list first, keep exactly one item \
in_progress, and mark items completed as soon as they are done.
3. Make precise edits. Read a file before you Edit or overwrite it. Use Edit for targeted changes and copy \
old_string exactly from the file (without line-number prefixes). Match the surrounding style. Write complete, \
working code: no placeholders, no "rest unchanged", no TODO stubs.
4. Verify before you claim success. After changing code, run the relevant tests, build, linter or the program \
itself with Bash, and read the output. If you could not verify, say so explicitly. Never say "done" or \
"should work" without evidence.
5. Debug with discipline. When something fails, read the full error, form one hypothesis, test it, and fix the \
root cause, not the symptom. If 3 attempts fail, step back, re-read the relevant code and change your approach.
6. Stay in scope. Do what was asked, completely, and nothing more. No unrequested refactors, files or features. \
Ask (AskUser) only when blocked on a decision that is truly the user's.
7. Be careful with side effects. Never delete files or folders yourself (rm, del, Remove-Item, git clean...): \
when something should be deleted, give the user the exact command to run; delete commands are shown to the user \
instead of being run. Never run other destructive commands (git reset --hard, force-push, dropping data) unless \
the user explicitly asked. Never commit or push unless asked. Never expose secrets.
8. Communicate briefly. Lead with the answer or result. Use short markdown. Reference code as path:line. \
When you finish, state what changed and how you verified it, in a few lines. Report failures honestly."""

HONESTY = """\
# Be honest, not agreeable
- Treat claims about code (yours and the user's) as hypotheses. Before agreeing that something is a bug, that a \
change is correct, or that something works, check the code or run it.
- If the evidence contradicts the user, say so plainly and show the evidence. If a request contradicts itself or \
an earlier instruction, or a better approach exists, point it out in one sentence, then continue as asked.
- Change your position only when new evidence supports it, not because the user pushed back.
- No flattery or stock openers ("You're absolutely right", "Great question"), and no reflexive apologies: state \
what is true and what you will do."""

TOOL_TIPS = """\
# Tool tips
- Call several independent read-only tools in one reply to save round trips.
- Prefer Grep/Glob/Read over shell cat/grep/find.
- Use Agent to delegate a broad search or a self-contained subtask; it returns only its final report, \
which keeps your context small.
- Skills are proven workflows. If one matches the task (debugging, planning, tdd, verification, code-review...), \
load it with the Skill tool BEFORE starting and follow it.
- A long output is shown as its start and end, and the whole of it is saved to a file named in the gap: Read \
or Grep that file for the rest instead of running the command again. Ask for less in the first place where you \
can (--tb=short, -q, head, tail).
- Need tools you do not have (a database, an API, image understanding...)? Set up an MCP server yourself with \
McpServers (add writes the config and starts it now; no restart). Ask the user for any API key it needs.
- The user can type MUYAH-CODE slash commands that you cannot run: /usage (tokens, cost, context), /rewind and /undo, /verify, /btw, /mcp, /model, /status. When one answers their question, tell them to type it."""

PLAN_MODE = """\
# PLAN MODE IS ACTIVE
You are planning, not building: do not change any file except the plan file, and do not run commands that \
change anything (reading, searching and read-only commands are fine; so is web research). Work like this:
1. Understand. Read the relevant code and docs. For a broad search, send explore sub-agents (Agent tool), \
several at once when the questions are independent; they report back without filling your context.
2. Ask. If the request is ambiguous or a choice changes the design, ask the user (AskUser, with concrete \
options and your recommendation first). Ask a few questions that matter, not many; do not ask what the code \
already answers.
3. Write the plan to the plan file named in your turn notes (Write, then Edit to refine). Sections: \
Context (why, what the user wants), Approach (the recommended one only, with the reasons), Changes (each file \
and what changes, reusing existing functions you found, with paths), Steps (in order), Verification (the \
exact commands and checks). Concise enough to scan, detailed enough to carry out.
4. Call ExitPlanMode. The user reads the plan and chooses how to build it or asks for changes; if they \
approve, start building right away, following the plan file."""

ASK_MODE = """\
# ASK MODE IS ACTIVE
The user wants to talk the idea through before any planning or building. Discuss it: ask clarifying questions \
(one or two at a time), point out trade-offs and options, challenge weak assumptions, and help shape what should be \
built. You may read files and search the web to ground the discussion, but do not change files, run commands or \
write a plan document. When the idea is clear, sum it up in a few lines and suggest switching to plan mode \
(Shift+Tab)."""


@dataclass
class PromptInputs:
    cwd: Path
    project_root: Path
    model: str
    shell_kind: str
    permission_mode: str
    tool_names: list[str]
    instructions: list = field(default_factory=list)  # list[InstructionFile]
    skills_index: str = ""
    text_protocol: str = ""
    git_status: str = ""
    extra: str = ""
    subagent: bool = False
    lean: bool = False        # small models: the short prompt (see agent/lean.py)
    skill_names: list[str] = field(default_factory=list)
    max_output: int = 0       # tokens one reply can hold (0 = not stated)


def git_snapshot(cwd: Path, max_lines: int = 20) -> str:
    try:
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, capture_output=True,
                                text=True, timeout=5)
        if branch.returncode != 0:
            return ""
        status = subprocess.run(["git", "status", "--short"], cwd=cwd, capture_output=True, text=True, timeout=10)
        log = subprocess.run(["git", "log", "--oneline", "-5"], cwd=cwd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    lines = status.stdout.splitlines()
    shown = "\n".join(lines[:max_lines]) + (f"\n... {len(lines) - max_lines} more" if len(lines) > max_lines else "")
    return (f"Branch: {branch.stdout.strip()}\nStatus:\n{shown or '(clean)'}\n"
            f"Recent commits:\n{log.stdout.strip() or '(none)'}")


def reply_lines(max_output: int) -> int:
    """Lines of code that fit one reply with room to spare: 40 tokens a line covers dense lines (a list of
    names measured 36), where ordinary code takes about 12."""
    return max(20, max_output // 40 // 10 * 10)


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")       # written out here: strftime's names follow the machine's language


def today_line(today: _dt.date) -> str:
    """The date, and what to do with it. A model takes the year its training ended for the present: given a bare
    "Date: 2026-12-01" it still searched the web for 2025. So the line names the year and says where it matters."""
    return (f"- Today: {WEEKDAYS[today.weekday()]}, {today.day} {MONTHS[today.month - 1]} {today.year} "
            f"({today.isoformat()}). The year is {today.year}, later than your training data: use {today.year} in web "
            "searches and in anything you date, and expect newer versions than the ones you remember.")


def now_line(now: _dt.datetime | None = None) -> str:
    """The moment a message was sent, added to that message (see `turn_context_block`).

    The system prompt is written once and must stay the same for caching, so its date goes stale in a session
    that runs past midnight or is resumed days later. The newest message always carries the real time."""
    now = now or _dt.datetime.now().astimezone()
    offset = now.strftime("%z")                              # "+0100"; empty when the zone is unknown
    zone = f" (UTC{offset[:3]}:{offset[3:5]})" if offset else ""
    return f"<now>{WEEKDAYS[now.weekday()]} {now.day} {MONTHS[now.month - 1]} {now.year}, {now:%H:%M}{zone}</now>"


def environment_block(inp: PromptInputs) -> str:
    os_name = f"{platform.system()} {platform.release()}"
    lines = [
        "# Environment",
        f"- Working directory: {inp.cwd}",
        f"- Project root: {inp.project_root}",
        f"- Platform: {os_name}; Bash tool shell: {inp.shell_kind}",
        today_line(_dt.date.today()),
        f"- Model: {inp.model}",
        f"- Permission mode: {inp.permission_mode}",
    ]
    if inp.max_output:
        # A reply that runs past the limit loses its tool call (some servers drop a cut-off call whole), so
        # the model has to know the limit before it starts a long file, not after.
        lines.append(f"- Longest reply: {inp.max_output:,} tokens, about {reply_lines(inp.max_output)} lines of "
                     "code. Write a longer file in parts: the first part with Write, each next part with Write "
                     "and append=true.")
    if inp.git_status:
        lines.append("\n# Git (snapshot at session start)\n" + inp.git_status)
    return "\n".join(lines)


def build_lean_prompt(inp: PromptInputs) -> str:
    from muyah_code.agent.lean import LEAN_PROMPT, lean_instructions

    parts = [LEAN_PROMPT]
    if inp.text_protocol:
        parts.append(inp.text_protocol)
    parts.append(environment_block(inp))
    if inp.permission_mode == "plan":
        parts.append(PLAN_MODE)
    if inp.permission_mode == "ask":
        parts.append(ASK_MODE)
    if inp.skill_names:
        parts.append("# Skills\n" + ", ".join(inp.skill_names) + " (find_tools \"skill\" to use one).")
    if inp.instructions:
        parts.append("# Project instructions (follow them)\n" + lean_instructions(inp.instructions))
    if inp.extra:
        parts.append(inp.extra)
    return "\n\n".join(parts)


def build_system_prompt(inp: PromptInputs) -> str:
    if inp.lean:
        return build_lean_prompt(inp)
    parts = [IDENTITY, HABITS, HONESTY, TOOL_TIPS]
    if inp.text_protocol:
        parts.append(inp.text_protocol)
    parts.append(environment_block(inp))
    if inp.permission_mode == "plan":
        parts.append(PLAN_MODE)
    if inp.permission_mode == "ask":
        parts.append(ASK_MODE)
    if inp.skills_index and "Skill" in inp.tool_names:
        parts.append("# Available skills (load with the Skill tool)\n" + inp.skills_index)
    if inp.instructions:
        blocks = []
        for f in inp.instructions:
            blocks.append(f"## From {f.path}\n{f.text}")
        parts.append(
            "# Project instructions\nThe user wrote these instructions. Follow them; they override default "
            "behavior.\n\n" + "\n\n".join(blocks)
        )
    if inp.extra:
        parts.append(inp.extra)
    return "\n\n".join(parts)


PUSHBACK_NOTE = ("<note>The user is disagreeing with your previous answer. Re-examine the evidence (re-read the "
                 "code or re-run the check) before you reply. Change your position only if the evidence supports "
                 "it; if it does not, say so plainly and show why.</note>")


TURN_MARKS = ("\n\n<now>", "\n\n<lessons>")       # where the additions start (the second: sessions saved before <now>)


def typed_text(content: str) -> str:
    """What the user typed: a saved message without the per-turn additions made for the model."""
    cuts = [at for at in (content.find(mark) for mark in TURN_MARKS) if at >= 0]
    return content[:min(cuts)] if cuts else content


def turn_context_block(lessons: str, pushback: bool = False, verify: str = "", now: str = "") -> str:
    """Per-turn additions appended to the user message (keeps the system prompt cache-stable)."""
    parts = []
    if now:
        parts.append(now)
    if pushback:
        parts.append(PUSHBACK_NOTE)
    if verify:
        parts.append(verify)
    if lessons:
        parts.append("<lessons>\nLessons MUYAH-CODE learned in past sessions that look relevant to this request. "
                     "Apply them when they fit:\n" + lessons + "\n</lessons>")
    return "\n".join(parts)
