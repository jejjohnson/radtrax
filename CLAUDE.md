# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Subagents** (`.claude/agents/`), both read-only, both used by
  `radtrax-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/api/capabilities.md` (gaussx, lineax and optimistix included) or
    elsewhere in the stack?
  - `numerics-reviewer`: static arrays in Equinox modules, NaN gradients,
    float32 in spectroscopy, Jacobians of batches, hand derivatives without
    an autodiff check, units, tolerances, package boundaries.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
