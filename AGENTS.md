# opencode-claude-bridge

## Architecture

- Only the OpenCode ≥ 2.0 plugin contract (`id` + `setup`) is supported. The V1
  `server()` implementation (auth.loader fetch wrapper with its 429/529
  response retry, auth.methods, model injection, 429 refresh-retry) was
  removed; OpenCode 1.x users stay on the 1.11.x releases. API 429/529
  responses are left to opencode's own retry loop; only the token endpoint
  is retried (`src/retry.ts`).
- The token endpoint gets JSON, like Claude Code, not form-urlencoded, and
  the code exchange must include `state` (`buildCodeExchangeBody`); leaving
  out `state` is what returns `400 Invalid request format`. Never log token
  request bodies: refresh tokens are single-use secrets.
- Never rotate Claude refresh tokens outside the integration `refresh`
  callback — they are single-use and only that callback's result is persisted.
  `getClaudeTokens()` is read-only. `invalid_grant` is permanent (token spent
  or revoked): when every refresh layer gets it, `refreshCredentialLayered`
  throws `REFRESH_TOKEN_DEAD_MESSAGE` telling the user to `claude login` or
  reconnect, instead of the raw token-endpoint error. Whenever the callback spends the Claude
  CLI's refresh token, the rotation must be written back to the CLI store
  (`writeBackClaudeCredentials`, compare-and-swap on the spent token) or the
  CLI is left holding a dead token. The macOS Keychain write goes through
  `security -i` on stdin (`-X` hex) so the secret never appears in argv.
- `resolveAccessToken` (inside `setup`) never takes over API-key traffic: an
  `env` connection, a non-OAuth stored credential, or an `x-api-key` header
  without a Bearer means passthrough. The Claude CLI token is only a fallback
  when no connection and no API key exist.
- Only HTTPS `anthropic.com` hosts (or an explicit HTTPS/loopback
  `ANTHROPIC_BASE_URL`) are rewritten — `isAnthropicApiUrl` is strict to stop
  suffix spoofing and HTTP token downgrade.
- The Claude prefix is registered on every kind in `V2_SYSTEM_HOOKS`
  (`context`, `compaction`, `generate`, `title`) — OpenCode dispatches each
  request kind to its own hook — and only applies in OAuth mode.
- `setup` comes from `createOpenCodeClaudeBridgeV2(deps)`; tests inject
  keychain, OAuth and profile dependencies through `deps` instead of touching
  the real Keychain or network.
- Failed OAuth API responses are logged to stderr and appended to
  `$XDG_DATA_HOME/opencode/log/claude-bridge-api-errors.log` from the
  `http.response` hook (after the one-shot 401 retry with the CLI token).
- Prompt-cache markers: `stripMessageCacheControlPreservingTail` drops
  OpenCode's earlier message-text markers but keeps the tail one, then
  `applyCacheBreakpoints` pins the system prompt and caps the total at 4
  (earliest dropped first) — never strip them wholesale, which silently
  disables caching.
- The outbound system prompt mirrors Claude Code's layout (`tys` in the
  2.1.319 binary): billing header (no cache), identity line as its own block
  (cached), then everything else joined with `"\n"` in one block (cached).
  `collapseSystemBlocks` builds it; `applyCacheBreakpoints` pins markers on
  the identity and final blocks. To re-check against a new binary, run
  `strings -n 8` on it and search for `__SYSTEM_PROMPT_STATIC_BREAKPOINT__`.
- `normalizeSystemBlocks` rewrites `opencode` → `claude` even inside paths
  (`/tmp/opencode` → `/tmp/claude`), and those paths don't exist. Every path
  it alters is recorded in a session `PathMap` (`src/path-rewrite.ts`), plus
  its `~/` and cwd-relative forms when it lives under home/cwd (tool titles
  use relative paths): tool inputs from the model are restored to real paths
  in the SSE translation, and the replayed history (tool inputs, tool
  results, text blocks — `hideRewrittenPathsInMessage`) gets the rewrite
  again so real paths never reach the model. Only paths in the map are
  hidden; arbitrary `.config/opencode` strings in tool output are not. Only
  the cached-prompt-less path calls `normalizeSystemBlocks`;
  `mergeSystemBlocks` doesn't rewrite.
- `TOOL_NAME_MAP` (OpenCode → Claude) is the single source of truth for tool
  names; `INBOUND_TOOL_NAME_MAP` is derived from it.
- Only OpenCode ≥ 2.2 tool schemas are supported: read/write/edit take `path`
  (not `filePath`), skill takes `id` (not `name`), todowrite items have no
  `priority`, and read `offset` is 1-based. When OpenCode bumps a minor
  version, re-check the tool input schemas in the installed binary
  (`grep -a -o` for e.g. `oldString:` / `path:t.annotate` in `opencode.exe`)
  — schema drift makes tool calls fail with "Missing key" errors.

- Opus 4.7+ and all 5.x models default `thinking.display` to `"omitted"`
  (empty thinking text), so `applyThinkingConfig` sets `display: "summarized"`
  whenever thinking is on and no display was sent. Model support for injected
  thinking is version-based (`supportsAdaptiveThinking`), not a name list:
  all 5.x families including Haiku get it; Haiku 4.x and Sonnet < 4.6 don't.

- CLI version priority: `ANTHROPIC_CLI_VERSION` → local `claude --version` /
  `~/.claude/.credentials.json` → npm `stable` dist-tag (24h cache in
  `~/.cache/opencode-claude-bridge/cli-version.json`, refreshed non-blocking
  from `setup()`) → hard-coded fallback. That logic lives in
  `src/cli-version.ts`; `src/constants.ts` stays plain values only (no I/O,
  no mutable state). Read it via `getCliVersion()` / `getUserAgent()` at call
  time, never capture it in a module-level const.
  `CLI_BUILD_ID`, `BETA_FLAGS` and the Stainless SDK version are NOT
  auto-updated — npm metadata doesn't expose them.

## Testing

- `npm test` builds with `tsc` and runs only `dist/index.test.js`.
