@AGENTS.md

## Claude Code specifics

`AGENTS.md` above is the authoritative, cross-tool source of truth. The notes here
apply only to Claude Code.

- Launch from the repository root so this file and `AGENTS.md` load in full at
  startup.
- The built-in **Explore** and **Plan** subagents do not load `CLAUDE.md` or
  `AGENTS.md`, so restate any must-follow constraint in their delegation prompt.
- Follow the worktree rules in `AGENTS.md`. If a coordinator or workflow already
  gave you an isolated checkout, reuse it rather than starting a second native
  `--worktree` or `isolation: worktree` checkout.
