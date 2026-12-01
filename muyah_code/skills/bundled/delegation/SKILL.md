---
name: delegation
description: Use when a task has parts you can hand to sub-agents - a broad search, several independent problems, a review of your change - so your own context stays small. Covers when to delegate and how to brief an agent.
---
# Delegating to sub-agents

A sub-agent starts with an empty context: it knows only what your brief says, and you see only its final
report. That keeps your context small. It also means it misses everything you did not tell it.

## Delegate when
- The answer needs many files read and you only need the conclusion: the `explore` agent.
- There are 2 or more independent problems (different files, different failures, no shared state): one
  `general` agent per problem.
- You want a check that is not anchored on your own reasoning: the `reviewer` agent, with the diff.
- An edit across several files is fully decided: the `editor` agent, with the exact edits.

## Do it yourself when
- It is a few tool calls, or you already know where to look.
- The parts depend on each other, or fixing one may fix the others: investigate together first.
- The work needs what this conversation knows and a brief cannot carry it.
- The model is slow: every sub-agent starts from zero and reads its files again. Delegate to protect a small
  context, not to save time.

## The brief is all the agent will know
1. Goal: one sentence, and what it is for.
2. Scope: the exact files, folders, test names. Paste the error text; do not describe it.
3. Known: what you already checked or ruled out, so it is not done twice.
4. Limits: what must not change ("read-only", "do not touch the tests").
5. Report: what to send back (paths with line numbers, the cause, what changed, how it was checked).

One agent per independent problem. Independent agents can be started in the same reply.

## When the report comes back
- It is a claim, not a fact: open the files it names and check the lines that matter before you rely on it.
- If two agents changed code, check they did not edit the same files, then run the whole test suite.
- Tell the user what was found. They did not see the report.
