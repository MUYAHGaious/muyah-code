---
name: skill-writing
description: Use when the user asks for a new skill, or when a workflow you just carried out will be repeated and is worth saving. Creates a SKILL.md that MUYAH-CODE can load by name.
---
# Writing a skill

A skill is a short procedure the agent loads when a task matches it. Only its name and description are in the
prompt all the time; the body costs nothing until it is loaded.

## Where it goes
- This project only: `.muyah/skills/<name>/SKILL.md`
- Every project: `~/.muyah/skills/<name>/SKILL.md`

`<name>` is lowercase words joined by `-`. The folder name is the skill's name.

## The file
```markdown
---
name: release-notes
description: Use when the user asks for release notes or a changelog entry. Builds it from the git log since the last tag.
---
# Release notes

1. Find the last tag: `git describe --tags --abbrev=0`
2. List what changed: `git log <tag>..HEAD --oneline`
3. Group the commits (fixes, features), write one line each, lead with what the user gains.
4. Done when: the entry is in CHANGELOG.md and `git diff` shows only that file.
```

## What makes a skill work
- The description decides whether the skill is ever used. Start it with "Use when", name the situation and
  the words a user would say, then say what the skill does in one more sentence.
- The body is steps, not an essay: numbered, each one an action with the exact command or tool.
- Say what "done" looks like and what to report.
- Keep it under about 400 words: a model with a small context reads every word each time.
- End with a short list of what must never happen, if there is any.
- To take input, write a dollar sign directly followed by the word ARGUMENTS in the body: that placeholder is
  replaced by what the user types after `/<name>`.
- Add `disable-model-invocation: true` to the frontmatter when only the user may start it.

## Check it
1. Read the file back. The frontmatter must open and close with a line of `---`.
2. Load it with the Skill tool by its name: it works in this session, no restart needed.
3. Carry out the workflow once using only the skill's text. Whatever you had to guess is missing: add it.
4. Tell the user its name and that typing `/<name>` starts it.
