# MUYAH-CODE guide

Everything in detail. For the overview, see the [README](../README.md).

- [Connect a model](#connect-a-model): providers, your own GPU, colibri and Soup, engine modes
- [Use it](#use-it): shortcuts, every command, working while it works, editors, worktrees, images, modes
- [How it thinks](#how-it-thinks), [Watch it think](#watch-it-think), [It learns](#it-learns)
- [Configuration](#configuration): settings, context, cost and budgets, several models, lean mode, hooks, MCP
- [Light on your machine](#light-on-your-machine), [Development](#development), [Roadmap](#roadmap)

## Connect a model

**The easy way: pick a provider and paste your key.**

```bash
muyah login            # or /provider inside a session
```

1. Choose a provider from the list. It includes Anthropic (Claude), OpenAI, Google Gemini, OpenRouter, Groq, DeepSeek, Mistral, xAI, Together, Fireworks, Cerebras, Moonshot (Kimi), Z.ai (GLM), Qwen, NVIDIA NIM, Hugging Face, plus local Ollama, LM Studio, llama.cpp and vLLM.
2. Paste your API key. The input is hidden.
3. Pick a model. The best coding models are listed first, and pressing Enter takes the default.

MUYAH-CODE then checks the key, tests one reply, saves everything and switches your session to it.

Useful details:
- **Keys you already have are detected.** If `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or similar is set, it offers to use it. Those keys are never copied to disk.
- **Where pasted keys go:** `~/.muyah/credentials.json`, never `settings.json`.
- **Switching providers:** `/profile anthropic` or `muyah --profile openai`.
- **Removing a key:** `/logout <provider>` or `muyah logout <provider>`.
- **Skipping the prompts:** `muyah login anthropic --key sk-ant-... -m claude-opus-5`.
- **Claude** is used through Anthropic's native API rather than a compatibility layer. That gives it adaptive thinking, prompt caching (cheaper repeat turns) and automatic refusal fallbacks. The default model is `claude-opus-5`.

Or, for your own GPU or a custom server, choose one of the following.

**A. Your Colab GPU (or RunPod / any Linux GPU box).**
1. Open `backend/muyah_server.ipynb` in Colab and pick a GPU runtime.
2. Choose the engine and model in the settings cell, then run all cells. The engines are `vllm` (HF models), `llamacpp` (GGUF models; set the model as `<hf repo>:<file.gguf>`) and `colibri` (huge MoE models).
3. The notebook starts the server, opens a tunnel, runs a PONG test and prints a command like this, which you then run on your computer:

```bash
muyah connect https://some-words.trycloudflare.com/v1 --model Qwen/Qwen2.5-Coder-32B-Instruct-AWQ --engine vllm --context-window 32768 --api-key <printed key>
```

The address is public, so the server asks for a key: a random one each run unless you set your own. The context window is in the command because not every server reports it (colibri does not).

**B. A server on your machine.**

```bash
muyah connect --scan                      # finds Ollama (11434), LM Studio (1234), vLLM/colibri/Soup (8000), llama.cpp (8080)
muyah serve ollama  -m qwen2.5-coder:14b --ctx 32768          # or start one: it waits until ready, then connects
muyah serve colibri -m /nvme/glm52_i4 --ctx 65536
muyah serve soup    -m ./output                                # your fine-tuned model
muyah serve llamacpp -m ./qwen2.5-coder-7b-q4_k_m.gguf --ctx 32768
muyah serve --status | --stop
```

**C. A hosted API.**

```bash
muyah connect https://openrouter.ai/api/v1 --api-key sk-or-... --model qwen/qwen3-coder
```

Every `connect` or `serve` saves a **profile**. Switch between profiles with `muyah --profile colab` or `/profile ollama` inside a session. `muyah doctor --deep` checks the whole setup, including a real completion and a tool-calling test.

### Huge models on your own hardware: colibri and Soup

MUYAH-CODE is built to drive models you run yourself, including ones far bigger than your GPU.

- **[colibri](https://github.com/JustVugg/colibri)** runs very large mixture-of-experts models from NVMe
  and RAM instead of VRAM. Build a model with colibri's tools, then start it and connect in one command:
  ```bash
  muyah serve colibri --model /nvme/glm52_i4 --ctx 65536
  ```
  MUYAH-CODE applies a preset made for it:
  - no request timeout, because the first token can take minutes;
  - no extra reflection calls;
  - one request at a time.

  The live view shows the long waits for what they are: *sent · waiting for reply*.
- **Soup** serves models you fine-tuned with it:
  ```bash
  muyah serve soup --model ./output
  ```
- **Free GPU:** the [server notebook](../backend/) runs vLLM, colibri or Soup on Colab. It prints the
  `muyah connect …` line to run on your computer.
- `muyah serve --status` shows the running server and `muyah serve --stop` stops it.

MUYAH-CODE starts and connects these engines, but it does not download or convert models: getting a model
ready is done with each engine's own tools. For one-command downloads, use `muyah serve ollama --model
qwen2.5-coder:14b`.

### Engine modes

Each engine gets a tuned preset. You select it with `--engine` or `muyah serve <engine>`.

| engine | preset | notes |
|---|---|---|
| `vllm` | timeout 600s | serve with `--enable-auto-tool-choice --tool-call-parser hermes` (Qwen) for native tools |
| `colibri` | **no timeout**, no reflection calls, 4k output | huge MoE on NVMe/RAM; first token can take minutes; one request at a time |
| `soup` | timeout 600s, 4k output | fine-tuned models via `soup serve`; runs in its own Python 3.10-3.12 env |
| `ollama` | started with `OLLAMA_CONTEXT_LENGTH` | Ollama silently truncates at its small default context otherwise |
| `llamacpp` | `--jinja` | native tool calling from the model's chat template |

> **Tunnels:** the server notebook opens two and prints both addresses.
> - **Cloudflare** stays up for the whole session, but drops a request that stays silent for about 100s (HTTP 524). A big model working through a long prompt can hit that before its first token.
> - **Pinggy** never drops a slow request, but a free address stops after 60 minutes.
>
> Cloudflare is tried first. If you keep getting 524 errors, connect with the Pinggy address instead.

## Use it

```bash
muyah                                   # interactive
muyah "fix the failing test in tests/test_api.py"
muyah -p "summarize this repo" --output-format json      # headless (CI, scripts)
git diff | muyah -p "review this diff"                   # stdin is attached to the prompt
muyah -c                                # continue the last session
muyah --resume                          # pick an earlier conversation from a list (or: muyah --resume <id>)
```

<img src="images/home.png" alt="The start screen with the / command menu open" width="820">

**Interactive shortcuts:**
- `/` opens the command menu: move with **↑/↓**, choose with **Enter**. Every list works this way (providers, models, permission prompts).
- `@path` attaches a file.
- `#note` saves a note to `MUYAH.md`.
- **Shift+Tab** cycles the modes, in this order:
  - **manual** asks before edits and commands;
  - **edit** accepts edits and asks before commands;
  - **ask** talks the idea through (questions, options, trade-offs) and changes nothing;
  - **plan** explores read-only and then shows a plan; you choose to build it in auto, edit or manual mode, or to keep planning;
  - **auto** runs on its own and asks only for risky actions.
- **Talk instead of typing:** press **F2** (or Ctrl+Space, or `/mic`), speak, then press it again or just stop talking. The words land in your prompt for you to edit; they are never sent on their own.
  - On Windows this opens Windows voice typing.
  - Elsewhere it records and transcribes with Groq Whisper (your `/provider groq` key), OpenAI, or any `/audio/transcriptions` URL (`"voice": {"url": ...}`).
  - Offline: `"voice": {"engine": "local"}` with the `voice-local` extra (faster-whisper).
  - The key can be changed with `"mic_key"`.
- **Type `/`** for the command list, at the prompt and while it works. ↑↓ choose, Tab completes, Enter runs it. While it works, a command runs when the turn ends.
- **Big pastes** show as `[Pasted text #1 +245 lines]`; the full text is sent.
- **While it works, keep typing.** **Enter** queues a message; the model gets it at the next step. **Esc** stops the current step and sends it right away.
- **Alt+Enter** / **Ctrl+J** inserts a newline.
- **Ctrl+C** stops a running reply, or clears what you typed. Press it twice on an empty line (or **Ctrl+D**) to exit.

| command | what it does |
|---|---|
| `/help` | all commands |
| `/provider` (or `/login`), `/logout <provider>` | pick a provider + paste an API key; remove a saved key |
| `/model [id]`, `/models`, `/profile [name]`, `/connect <url>` | switch backends at runtime (the context window is re-detected) |
| `/mode [manual\|edit\|ask\|plan\|auto]`, `/plan` | modes (also Shift+Tab) |
| `/undo`, `/rewind` (Esc Esc) | go back to before the last turn, or any earlier one: code, conversation or both (commands' changes included). Snapshots of a project no session has used for 30 days are removed (`rewind.keep_days`); started in Desktop, Documents or Downloads themselves, only files edited with Write/Edit can be restored |
| `/verify [quick\|full\|e2e]` | check the last changes only when you ask: lint + the changed files' tests, the whole suite, or run the app end to end |
| `/mic` (F2, Ctrl+Space) | talk instead of typing (Windows voice typing, or Whisper elsewhere) |
| `/btw <question>` | a side question, answered now and never added to the conversation (also while it works) |
| `/mcp [enable\|disable\|reconnect <name>]` | MCP servers: status, or switch one off/on (remembered per project) |
| `/compact [focus]`, `/context` | context management |
| `/skills`, `/<skill> [args]`, `/agents` | workflows and sub-agents |
| `/lessons`, `/good [note]`, `/bad [what was wrong]`, `/learn on\|off` | the learning system |
| `/init`, `/memory` | project instructions (`MUYAH.md`) |
| `/resume`, `/sessions`, `/export` | sessions |
| `/viz`, `/viz stop` | live view of the agent in your browser (or run `muyah viz` in another terminal) |
| `/theme [teal\|muyah\|ocean\|forest\|mono\|light]` | color theme (saved; default: light teal) |
| `/usage [--all]` (or `muyah usage`) | cost, tokens, cache hits, where the tokens went, the context, today and 7 days, your provider's limits |
| `/status`, `/doctor`, `/config`, `/permissions`, `/tools`, `/mcp` | inspection |

### While it works

- **Type while it works.** What you type goes into the queue, shown as one grey block under the spinner.
  - Queued messages go in at the agent's next step.
  - **↑** picks a queued message; then **Enter** edits it and **Delete** removes it.
  - **Esc** stops the current step. Your queued messages then run one at a time, oldest first, and each
    Esc moves on to the next.
- **`/btw …`** typed there is answered on the side, without stopping or changing the turn.
- **Notifications.** When a turn finishes or needs your approval while you are in another window,
  MUYAH-CODE notifies you:
  - OSC 9/777/99 on iTerm2, WezTerm, Ghostty, kitty and VTE terminals;
  - a toast on Windows;
  - a notification on macOS;
  - otherwise the terminal bell.

  `"notify": "off"` turns this off, and a `Notification` hook runs your own command.

### In your editor (ACP)

`muyah acp` runs MUYAH-CODE as an [Agent Client Protocol](https://agentclientprotocol.com) agent. Editors
start it for you: you chat in the editor's agent panel, approve changes there, and see real diffs.
- **What the agent sees:** your unsaved buffers.
- **Plans and modes:** the plan and the mode switcher (manual, edit, ask, plan, auto) work.
- **Stop:** stops the turn.
- **Everything else** is the same MUYAH-CODE: your providers, models, skills, hooks, lessons and cost tracking.

**Zed** (`settings.json`):

```json
{ "agent_servers": { "MUYAH-CODE": { "command": "muyah", "args": ["acp"] } } }
```

**JetBrains IDEs** (AI Assistant, then *Add custom agent*, in `acp.json`):

```json
{ "agent_servers": { "MUYAH-CODE": { "command": "muyah", "args": ["acp"] } } }
```

**Neovim**: in CodeCompanion or avante.nvim, add an ACP adapter whose command is `muyah acp`.

### Worktrees

`muyah --worktree fix-login` works in `.muyah/worktrees/fix-login` on branch `muyah/fix-login`, so
parallel sessions never touch each other's files.
- **When it's created:** files listed in `.worktreeinclude` (such as `.env`) are copied in, and
  `.muyah/worktree-setup` runs.
- **On exit:** a worktree with no changes is removed. One with changes is kept, and you get the commands
  to merge it or remove it.
- **Sub-agents** with `isolation: worktree` get one of their own.

### Images and the browser

- **How images get in:**
  - `@screenshot.png` in your prompt;
  - dragging an image into the terminal;
  - Read on an image;
  - an MCP tool that returns a screenshot.
- **Models that can't see images** get a note instead. `"vision": true/false` overrides the detection.
- **The built-in browser** (Playwright MCP, Node 18+) starts the first time the agent calls `Browser`, so
  it costs nothing until then. The `ui-check` skill and `/verify e2e` use it to check web UIs like a
  user would. `"mcp": {"browser": false}` turns it off.

### Modes

**Shift+Tab** cycles **manual → edit → ask → plan → auto**. Each mode has its own color in the status line,
and a switch while it works applies from the agent's next action.

| Mode | What it does |
|---|---|
| **manual** (default) | Asks before edits, commands and network access. Read-only commands such as `git status` or `ls` never ask. |
| **edit** (violet) | Accepts file edits inside the project; asks before commands. |
| **ask** (cyan) | Talks the idea through: questions, options, trade-offs. It may read and search, but changes and runs nothing. |
| **plan** (green) | Read-only: the agent explores, then shows a plan. You choose to build it in auto, edit or manual mode, or to keep planning. |
| **auto** (yellow) | Runs on its own and says so under each step. Still asks for risky actions: `git push`, `git reset --hard`, publishing, `sudo`, piping downloads into a shell, and edits outside the project. |
| bypassPermissions | No checks at all. Only with `--mode bypassPermissions`, for throwaway environments. |

**A new folder is trusted first.** The first time you open a folder, MUYAH-CODE asks before anything from
it can load, because a folder's own hooks and MCP servers can run commands.

<img src="images/trust.png" alt="The trust check for a new folder" width="820">

**Deletes are never run by the agent, in any mode** (bypass included). It shows you the command and what it
would remove, puts it on your clipboard, and carries on without it.

<img src="images/permission.png" alt="A permission prompt showing the exact diff before an edit" width="820">

When asked, you can answer **y**, **a** (always allow this session), **p** (always allow in this project, saved to `.muyah/settings.local.json`), **n**, or type what to do instead.

Rules use the Claude Code syntax:

```json
{"permissions": {"allow": ["Bash(npm run test:*)", "Edit(src/**)", "WebFetch(domain:docs.python.org)"],
                 "deny":  ["Bash(rm -rf *)", "Write(**/.env)"]}}
```

## How it thinks

These habits are written into the system prompt:
- It explores before it edits, and it must **Read a file before editing it**.
- It plans anything with 3 or more steps in a **todo list**.
- It **verifies with real commands** before claiming success, and it reports failures honestly.

**Skills** are workflows it loads on demand. The bundled ones are `debugging`, `planning`, `verification`, `tdd`, `code-review`, `brainstorming`, `commit`, `delegation` (when to use sub-agents and how to brief them), `skill-writing` (it writes a new skill for you), `documents` and `ui-check`. You can add your own:
- Put them in `.muyah/skills/<name>/SKILL.md` or `~/.muyah/skills/`, or ask MUYAH-CODE to write one.
- A skill written during a session works right away; no restart is needed.
- A skill's `allowed-tools` run without asking while you use it. A skill written or changed during the session does not get that until the next session, so the model cannot write itself a pass.
- Claude Code `.claude/skills` also load.

**It knows the date and the time.** The prompt names today's day and year and tells the model to use that year, since a model otherwise takes the year its training ended for the present. Each message you send carries the time it was sent, and a web search that names a recent past year is told today's date.

**Sub-agents** (`explore`, `general`, `reviewer`, `editor`, or your own in `.muyah/agents/*.md`) work in a fresh context and hand back only a report. That keeps a small context window clean. `reviewer` is read-only: it looks at a finished change for real bugs and reports them with file, line and a way to trigger each.

## Watch it think

Open the live view in your browser and keep it next to your terminal. It is a board of panels you can pan
and zoom, like a design canvas. Every panel shows the real content, as it happens:
- **You**: your prompt, and messages you typed while it works (queued, then delivered).
- **Model**: its true state (preparing, *sent · waiting for reply*, streaming, idle, failed), with the
  thinking and the answer as they stream.
- **Terminal**: every command, its output and exit code.
- **A panel per file**: the content being written, the diff of an edit, the lines that were read.
- **A panel per sub-agent**, created when it spawns, with its own steps.
- **Skills** (the skill in use and its instructions), **MCP** servers and their calls, **Hooks**, the
  **Plan**, **Lessons** and the **Context** window.

Click any panel or item for the full detail: a whole file history, full command output, a lesson and where
it is stored. States are real events, never animation guesses: a tool waiting for your approval shows as
waiting, not running. **Fit all** shows the whole board and **Follow** keeps the active panel in view.

The **Activity** panel is the full log of every state change. Filter it (model calls, tools, commands,
sub-agents, hooks, errors) and open any line to see the raw event. Every session's log is also saved
next to its transcript, so `muyah viz --replay` can play any past session again.

<p align="center">
  <img src="images/live-view.webp" alt="Live view of a two-turn session: a skill, an MCP call, two sub-agents, approvals, tests written first, a message queued while it works, live charts" width="900">
</p>

There are two ways to open it:

```bash
muyah viz                 # in a second terminal, in the same folder: follows your session live,
                          #   and switches to the next one when you start another
/viz                      # or type this inside a session (MUYAH-CODE also offers it at startup)
muyah viz --replay [id]   # replay the last (or any) recorded session: --speed 0.1 to 16, seek, pause
```

The page is served on `127.0.0.1` only, behind a random token. It is self-contained, so nothing is loaded from the internet.

## It learns

1. **Signals.** During each turn MUYAH-CODE records what happened: tool errors, *errors that were later fixed*, loops and step limits. It also records your feedback: `/good`, `/bad`, and corrections such as "no, that's wrong…".
2. **Reflection.** When a turn produced meaningful signals, one small model call extracts 0–3 generalizable **lessons**. They're stored in `~/.muyah/lessons.jsonl` (global) and `.muyah/lessons.jsonl` (this project), and near-duplicates are merged.
3. **Recall.** For each new request, the most relevant lessons (BM25 × usefulness score) are attached to your message.
4. **Scoring.** Lessons used in turns you accept gain score. Lessons used in turns you correct lose score, and consistently harmful ones are pruned. `/lessons` shows them and lets you delete any.

**Measure it.** `muyah eval` runs the bundled benchmark tasks (fix a bug, add a CLI flag, implement a function, a multi-file rename, a traceback fix) headless against your current model and records the pass rate in `~/.muyah/evals.jsonl`. `muyah eval --no-learn` gives a baseline without lessons.

## Configuration

Settings are layered. Each layer overrides the one before it:
1. defaults
2. `~/.muyah/settings.json`
3. `.muyah/settings.json`
4. `.muyah/settings.local.json`
5. `--settings`
6. the active profile
7. `MUYAH_*` environment variables
8. CLI flags

Your old colab-code config is imported automatically on first run.

```json
{
  "base_url": "http://localhost:8000/v1", "model": "…", "api_key": "none",
  "context_window": 0,          // 0 = ask the server, then the model table, then 16384
  "max_tokens": 4096, "temperature": 0.2, "request_timeout": 300,   // 0 = never time out
  "tool_mode": "auto",          // auto | native | text
  "extra_body": {},             // sent with every request: settings only your server understands (see below)
  "compact_threshold": 0.8, "max_steps": 60, "bash_timeout": 120, "shell": "auto",
  "theme": "teal",
  "learning": {"enabled": true, "reflect": true, "max_lessons_in_prompt": 5},
  "permissions": {"mode": "default", "allow": [], "ask": [], "deny": []},
  "hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python guard.py"}]}]},
  "profiles": {"colab": {"base_url": "https://…/v1", "model": "…", "engine": "vllm"}}
}
```

**Settings only your server understands** go in `extra_body`, best inside the profile for that server:
- Sampling the model's makers recommend: `muyah config set profiles.colab.extra_body '{"top_k": 20, "min_p": 0}'`
- llama.cpp without thinking (faster, shorter replies): `{"chat_template_kwargs": {"enable_thinking": false}}`
- It is dropped when you switch to another provider, so one server's settings never reach another.

**Context handling for any model size:**
- **Window size:** taken from your setting, else the server's `/v1/models`, else a table of known models, else 16,384.
  - When it falls back to 16,384, `muyah connect` and the first prompt of a session say so, with the command to set the real size. colibri does not report its `--ctx` value, so pass `--context-window` when you connect to it.
- **Estimate calibration:** the token estimate is corrected using the real `prompt_tokens` the server reports.
- **When to compact:** at 80% of the window. Old tool outputs are pruned first, then older turns are summarized.
  - After a summary the conversation takes at most half of the room it has (the window minus the prompt and the tool list), so there is space to work before the next one.
- **Overflow errors:** if the server still reports a context overflow, an emergency compaction runs and the request is retried.
- **Scaled budgets:** output and tool-output limits scale with the window.
- **Files longer than one reply:** a reply can hold at most `max_tokens` tokens (never more than a quarter of the window). When that limit cuts a `Write` off, the complete lines that arrived are saved, and the model appends the rest with `Write` and `append: true`, part after part. A cut-off call never replaces a file that already exists.
  - Some servers send the content before the file name (llama.cpp with Qwen does). When such a call is cut off, the lines are kept as `KEPT-1`, and the model only has to give the file name with `KEPT-1` as the content.
- **A reply that repeats itself is stopped** once the same block has streamed six times in a row (1,500 characters or more), instead of running to the output limit. For a `Write`, one copy of the repeated lines is kept. Switch it off with `"repeat_guard": false`.
- **Long tool output is kept whole.** When a command's output is too long for the conversation, the model gets the start and the end, and the whole output is saved under `~/.muyah/outputs` (for 7 days) so it can read the rest instead of running the command again. `Read` gives a big file as whole lines that fit, with the line range.
- **You see a tool call being written:** the status line names it and counts it (`Writing Write(src/app.py)… 3,240 chars`). Servers that send nothing until a call is complete (colibri) cannot show this.
- **Prompt caching:** the system prompt stays byte-for-byte stable between turns, and per-turn material goes after it.
  - Local servers (vLLM, colibri, llama.cpp) reuse their prefix cache instead of re-reading everything.
  - On Anthropic the stable part is marked for caching. Cached input is billed at about a tenth of the normal price, so long sessions cost much less.

**Cost and budgets.** Every model call is counted: the agent's, sub-agents', compaction, learning and web page
summaries. Each one is priced, and cached input is priced separately.
- **Prices** come from your own `pricing.models` first, then OpenRouter's live list, then LiteLLM's public
  price table. A copy of that table ships with MUYAH-CODE and is refreshed once a day.
- **Self-hosted is free:** a model on your machine, your network or your own tunnel (Colab) costs $0.
- **Never guessed:** a model found in no price list shows as "unpriced".
- **Where it shows:** the status line shows what the session has cost so far, and the line after each turn shows that turn's cost.
- **Budgets:** `{"budget": {"session_usd": 5, "daily_usd": 20}}`.
  - At 80% of a limit you get a warning.
  - At 100% the agent asks before sending the next request. With `-p`, it stops instead; `--max-cost 2` sets a session limit there.

```json
{"pricing": {"models": {"my-finetune": {"input": 0.5, "output": 1.5, "cache_read": 0.05}}}}   // $ per 1M tokens
```

**Several models working together.** Each part of the work can use the model that fits it. Anything not set
uses your main model.

```json
{
  "models": {
    "explore":   "groq:llama-3.1-8b-instant",   // the explore sub-agent: many cheap reads
    "edit":      "deepseek-chat",                // the editor sub-agent applies changes the main model describes
    "summarize": "gemini:gemini-2.5-flash",      // compaction, learning, web page summaries
    "strong":    "anthropic:claude-opus-5"       // where the main model escalates when it is stuck
  },
  "fallback": ["openrouter"]                     // answers when your provider fails (rate limit, 5xx, network)
}
```

- **What a model can be:** a saved profile, `provider:model` (that provider's own saved key is used; your main
  key is never sent to another provider), or a bare model id on your main endpoint.
- **Sub-agent definitions** can set `model:`. Claude Code's `opus`/`sonnet`/`haiku`/`inherit` also work. The
  Agent tool can also pick a model role per call.
- **Escalation happens only on hard failure signals:**
  - two malformed tool calls;
  - the same edit failing twice;
  - the same failing command twice;
  - four steps in a row where every call failed.

  When one of these happens, the next bigger model takes over (explore/edit → main → strong) and sees the
  failed attempts. The terminal says so, e.g. `Escalated explore (llama-3.1-8b) → main (…): two malformed
  tool calls`. An escalation lasts for the rest of that turn.
- **Fallback** switches for that one request only, and it is always announced. `/status` lists the roles and
  the fallbacks.

**Lean mode for small models.** `"prompt_profile": "auto"` (the default) switches to lean when the context
window is under 32k, or when a model of 14B or fewer runs on your own machine.
- **What changes:** a ~400-token prompt and the six core tools with short descriptions (Read, Edit, Write,
  Bash, Grep, Glob). Everything else (web, todos, skills, sub-agents, MCP) is one `find_tools` call away.
- **The saving:** each request's fixed cost drops from about 4,400 to 1,200 tokens.
- **Compare the two** on your model with `muyah eval --prompt lean` and `--prompt full`.

**Hooks** follow Claude Code's format: `PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Stop` and more.
- The hook gets JSON on stdin.
- Exit code `2` blocks the action.
- To modify the action, print JSON such as `{"hookSpecificOutput": {"permissionDecision": "deny"}}`.

**MCP servers** are configured in `.mcp.json` or `~/.muyah/mcp.json` (stdio or HTTP). Their tools appear as `mcp__<server>__<tool>`.

## Light on your machine

Measured with `python scripts/bench_resources.py --others` on Windows 11 (12 CPUs, 32 GB). **Startup** is the
wall time of `--version`. **Ready** is the time to the first prompt; the pseudo-terminal's own 3.1 s is
subtracted. **Idle** is the prompt sitting still, sampled over 5 s after start-up settled.

The 50-step columns come from a scripted 50-step session with reads, searches, commands and streamed replies,
run against a local fake model. They measure the CLI itself, not the model. Other CLIs can't be pointed at that
fake model without their accounts, so only their startup and idle numbers are shown. Their first screen may be a
login screen.

| CLI | startup (s) | ready (s) | idle RAM (MB) | idle CPU % | 50-step peak RAM (MB) | 50-step CPU % |
|---|---|---|---|---|---|---|
| MUYAH-CODE 1.0.0 | 0.11 | 1.84 | 66 | 0.0 | 75 | 15 |
| Claude Code 2.1.278 | 0.08 | – | 230 | 0.6 | – | – |
| Codex CLI 0.130.0 | 0.17 | – | 106 | 0.0 | – | – |
| Gemini CLI 0.60.0 | 2.09 | – | 391 | 0.0 | – | – |
| OpenCode 1.18.31 | 0.94 | – | 795 | 8.4 | – | – |

CI runs the same script on every push and fails if MUYAH-CODE goes over its ceilings (4 s startup, 250 MB
idle, 350 MB during a session).

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q          # parser, tools, permissions, context, learning, hooks, the full agent loop
python -m ruff check .       #   against a scripted fake OpenAI server, headless CLI, REPL, eval harness
```

**Layout:**
- `muyah_code/llm`: client and text tool-call parser.
- `tools/`: the built-in tools.
- `agent/`: the loop, context management and prompts.
- `permissions.py`, `hooks.py`, `session.py`, `subagents.py`
- `learning/`: lessons and eval.
- `ui/`: terminal, REPL and commands.
- `events.py` + `viz/`: the event stream and the live/replay web view (`scripts/make_viz_demo.py` records the demo).
- `mcp/`
- `backends.py` / `serve.py`: model servers.
- `backend/`: the server notebook.
- `scripts/`: `make_screenshots.py`, `record_cli_demo.py` and `record_viz_gif.py` make the README images and
  videos from the real UI; `bench_resources.py` measures RAM and CPU.
- `evals/`: benchmark tasks.

## Roadmap

- **Self-training loop:** MUYAH-CODE's session transcripts and lessons are a record of its own successful work. Once there's enough of it, [Soup](https://github.com/MakazhanAlpamys/Soup) can fine-tune a LoRA on that data, and `muyah serve soup` can serve the result.
- More eval tasks, per language.
