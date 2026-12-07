import { createHash, randomUUID } from "node:crypto";
import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { homedir, hostname, userInfo } from "node:os";
import { dirname, join } from "node:path";
import {
  createAuthorizationRequest,
  exchangeCodeForTokens,
  parseAuthCode,
  parseOAuthRedirect,
  safeEqual,
  refreshTokens,
  startOAuthCallbackServer,
  type OAuthTokens,
} from "./oauth.js";
import {
  getClaudeTokens,
  getLastKeychainError,
  readClaudeCliTokens,
  writeBackClaudeCredentials,
} from "./keychain.js";
import type { ClaudeCliTokens, CredentialSource } from "./keychain.js";
import {
  BETA_FLAGS,
  OAUTH_BETA_FLAG,
  ANTHROPIC_VERSION,
  BILLING_CCH,
  STAINLESS_HEADERS,
  PROFILE_URL,
  CLI_BUILD_ID,
  ENTRYPOINT,
  DEFAULT_EFFORT,
  CLEAR_THINKING_TYPE,
  THINKING_DISPLAY,
  SESSION_ID,
  PLUGIN_ID,
  MANUAL_REDIRECT_URL,
} from "./constants.js";
import { getCliVersion, getUserAgent, refreshCliVersion } from "./cli-version.js";
import {
  getClaudeTools,
  translateArgsOpencodeToClaude,
  translateToolArgsJsonString,
  computeFingerprint,
  extractFirstUserMessageText,
  shouldUseClaudeToolSchemas,
} from "./claude-tools.js";
import type { ToolDefinition } from "./claude-tools.js";
import { createSseProcessor } from "./stream.js";
import {
  applyRewrittenPaths,
  collectRewrittenPaths,
  hideRewrittenPathsInMessage,
  mapStrings,
  restoreRewrittenPaths,
  rewriteOpencodeText,
} from "./path-rewrite.js";
import type { PathMap } from "./path-rewrite.js";

// ── Types ──────────────────────────────────────────────────────────

type OAuthProfile = {
  account?: { uuid?: string };
};

type ClaudeSystemPromptCache = {
  system?: Array<{ type?: string; text?: string; cache_control?: unknown }>;
  billing?: {
    ccVersion?: string;
    ccVersionSuffix?: string;
    ccEntrypoint?: string;
  };
};

const TOOL_NAME_MAP: Record<string, string> = {
  bash: "Bash",
  read: "Read",
  glob: "Glob",
  grep: "Grep",
  edit: "Edit",
  write: "Write",
  task: "Agent",
  webfetch: "WebFetch",
  todowrite: "TodoWrite",
  skill: "Skill",
  question: "AskUserQuestion",
  plan_enter: "EnterPlanMode",
  plan_exit: "ExitPlanMode",
};

const INBOUND_TOOL_NAME_MAP: Record<string, string> = Object.fromEntries(
  Object.entries(TOOL_NAME_MAP).map(([opencode, claude]) => [claude, opencode]),
);

// ── Helpers ────────────────────────────────────────────────────────

const CLAUDE_PREFIX =
  "You are a Claude agent, built on Anthropic's Claude Agent SDK.";

/** Every identity line Claude Code may send as its own system block. */
const CLAUDE_IDENTITY_LINES = [
  "You are Claude Code, Anthropic's official CLI for Claude.",
  "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.",
  CLAUDE_PREFIX,
];

/**
 * Derive a human-readable display name from a Claude model ID.
 *
 * Matches `claude-{family}-{major}-{minor}[-{date}]` (the convention used
 * for every Claude model family to date) and renders e.g.
 *   claude-opus-4-7            -> "Opus 4.7"
 *   claude-haiku-4-5-20251001  -> "Haiku 4.5"
 *   claude-sonnet-4-6          -> "Sonnet 4.6"
 *
 * Falls back to the raw model ID if the convention doesn't match, so future
 * naming changes are surfaced truthfully instead of silently wrong.
 */
export function deriveModelDisplayName(modelId: string): string {
  const m = modelId.match(/^claude-([a-z]+)-(\d+)-(\d+)(?:-\d+)?$/i);
  if (!m) return modelId;
  const [, family, major, minor] = m;
  const capitalized = family.charAt(0).toUpperCase() + family.slice(1).toLowerCase();
  return `${capitalized} ${major}.${minor}`;
}

/**
 * Rewrite model-identity lines inside the cached Claude Code system prompt
 * so they reflect the model actually being requested. Without this, every
 * request (regardless of selected model) gets a system prompt claiming
 * "You are powered by the model named Sonnet 4.6", which can bias behavior.
 */
export function rewriteSystemBlocksForModel(
  blocks: Array<{ type?: string; text?: string }>,
  modelId: string | undefined,
): Array<{ type?: string; text?: string }> {
  if (!modelId) return blocks;
  const display = deriveModelDisplayName(modelId);

  return blocks.map((block) => {
    if (block?.type !== "text" || typeof block.text !== "string") return block;
    let text = block.text;

    text = text.replace(
      /You are powered by the model named [^\n]+? The exact model ID is [a-z0-9.-]+\./g,
      `You are powered by the model named ${display}. The exact model ID is ${modelId}.`,
    );

    return { ...block, text };
  });
}

/**
 * The Messages API takes `system` as a plain string or as text blocks; the
 * request rewrite (billing header, prompt shaping) works on blocks only.
 */
export function toSystemBlocks(system: unknown): unknown {
  if (!system) return [];
  if (typeof system === "string") return [{ type: "text", text: system }];
  return system;
}

/**
 * Build the outbound system prompt when a captured Claude Code prompt is
 * cached: billing header, then the Claude Code blocks, then OpenCode's own
 * system blocks (which carry AGENTS.md, environment info and skills). Any
 * billing block already present in OpenCode's system is dropped so the
 * header appears exactly once. When the Claude Code blocks already carry
 * CLAUDE_PREFIX, the copy the `context` hook prepended to OpenCode's system
 * is stripped so the identity line isn't sent twice.
 */
export function mergeSystemBlocks(
  billingHeader: string,
  claudeSystem: Array<{ type?: string; text?: string }>,
  opencodeSystem: Array<{ type?: string; text?: string }>,
): Array<{ type?: string; text?: string }> {
  const claudeHasPrefix = claudeSystem.some(
    (block) => typeof block?.text === "string" && block.text.includes(CLAUDE_PREFIX),
  );
  const opencode = opencodeSystem
    .filter((block) => !block?.text?.startsWith("x-anthropic-billing-header:"))
    .map((block) => {
      if (!claudeHasPrefix || typeof block?.text !== "string") return block;
      if (block.text.startsWith(`${CLAUDE_PREFIX}\n\n`)) {
        return { ...block, text: block.text.slice(`${CLAUDE_PREFIX}\n\n`.length) };
      }
      if (block.text === CLAUDE_PREFIX) return { ...block, text: "" };
      return block;
    })
    .filter((block) => block?.text !== "");
  return [
    { type: "text", text: billingHeader },
    ...claudeSystem,
    ...opencode,
  ];
}

/**
 * Lay the system prompt out the way Claude Code 2.x does: the billing header,
 * then the identity line as its own block, then everything else joined with
 * "\n" into one block. An identity line leading a larger block is split off.
 * Existing cache markers are dropped; applyCacheBreakpoints sets them on the
 * identity and final blocks, as Claude Code does.
 */
export function collapseSystemBlocks(
  system: Array<{ type?: string; text?: string; cache_control?: unknown }>,
): Array<{ type: string; text: string }> {
  let billing: string | undefined;
  let identity: string | undefined;
  const rest: string[] = [];
  for (const block of system) {
    let text = block?.text;
    if (typeof text !== "string" || text === "") continue;
    if (billing === undefined && text.startsWith("x-anthropic-billing-header:")) {
      billing = text;
      continue;
    }
    if (identity === undefined) {
      const line = CLAUDE_IDENTITY_LINES.find((l) => text === l || text!.startsWith(`${l}\n`));
      if (line) {
        identity = line;
        text = text.slice(line.length).replace(/^\n+/, "");
        if (text === "") continue;
      }
    }
    rest.push(text);
  }
  const out: Array<{ type: string; text: string }> = [];
  if (billing !== undefined) out.push({ type: "text", text: billing });
  if (identity !== undefined) out.push({ type: "text", text: identity });
  if (rest.length > 0) out.push({ type: "text", text: rest.join("\n") });
  return out;
}

export function stripSystemCacheControl(
  system: Array<{ type?: string; text?: string; cache_control?: unknown }>,
): Array<{ type?: string; text?: string }> {
  return system.map((block) => {
    if (!("cache_control" in block)) return block;
    const { cache_control, ...rest } = block;
    return rest;
  });
}

/**
 * Strip OpenCode's cache_control from message TEXT blocks, but PRESERVE the
 * breakpoint on the tail (last) message.
 *
 * OpenCode's automatic cache policy marks the tail message's final content part
 * with cache_control (the prompt-prefix cache breakpoint). We must strip the
 * client-set cache_control on the Claude Code subscription endpoint — EXCEPT the
 * single tail breakpoint. Without it, a text-tailed request (e.g. a plain user
 * turn, or a compaction/summary request whose last message is text) has no
 * surviving breakpoint and Anthropic never reads the warm prefix (cache_read 0);
 * only tool-block-tailed requests cached, because non-text blocks are never
 * stripped here. Keeping the one tail breakpoint restores caching for every
 * request shape without ADDING breakpoints (stays within Anthropic's 4-breakpoint
 * cap — OpenCode already placed and capped it). Mutates in place.
 */
export function stripMessageCacheControlPreservingTail(
  messages: Array<{ content?: unknown }>,
): void {
  const tailIndex = messages.length - 1;
  for (let index = 0; index < messages.length; index++) {
    if (index === tailIndex) continue; // preserve the tail message's breakpoint
    const content = messages[index]?.content;
    if (!Array.isArray(content)) continue;
    for (const block of content) {
      if (block && block.type === "text" && "cache_control" in block) {
        delete block.cache_control;
      }
    }
  }
}

/** Anthropic rejects requests with more than this many cache breakpoints. */
export const MAX_CACHE_BREAKPOINTS = 4;

/**
 * Cap prompt-cache breakpoints at MAX_CACHE_BREAKPOINTS instead of stripping
 * them, so caching keeps working:
 *
 * - The last non-empty system block always gets a breakpoint: it caches tools
 *   + the whole (stable) system prompt, the biggest invariant prefix.
 * - A Claude Code identity-line block gets one too, as Claude Code marks it.
 * - Over the limit, the earliest markers are dropped first. The system
 *   breakpoints above and the latest message markers (which carry the cache
 *   from one turn to the next) survive. A top-level `cache_control` uses one
 *   slot.
 * - Added breakpoints use ttl "1h" when any other marker does, since a 1h
 *   marker may not follow a 5m one.
 */
export function applyCacheBreakpoints(parsed: any): void {
  type Holder = Record<string, unknown>;
  const isObject = (v: unknown): v is Holder => !!v && typeof v === "object";
  const tools: Holder[] = Array.isArray(parsed.tools) ? parsed.tools.filter(isObject) : [];
  const system: Holder[] = Array.isArray(parsed.system) ? parsed.system.filter(isObject) : [];
  const messageBlocks: Holder[] = [];
  if (Array.isArray(parsed.messages)) {
    for (const msg of parsed.messages) {
      if (Array.isArray(msg?.content)) messageBlocks.push(...msg.content.filter(isObject));
    }
  }
  // Prefix order: tools → system → messages.
  const ordered = [...tools, ...system, ...messageBlocks];
  const marked = () => ordered.filter((b) => b.cache_control != null);

  const systemEnd = [...system]
    .reverse()
    .find((b) => b.type === "text" && typeof b.text === "string" && b.text.length > 0);
  const identity = system.find(
    (b) => b.type === "text" && CLAUDE_IDENTITY_LINES.includes(b.text as string),
  );
  const pinned = [identity, systemEnd].filter((b): b is Holder => !!b);
  const usesHourTtl = marked().some(
    (b) => isObject(b.cache_control) && b.cache_control.ttl === "1h",
  ) || (isObject(parsed.cache_control) && parsed.cache_control.ttl === "1h");
  for (const block of pinned) {
    if (block.cache_control != null) continue;
    block.cache_control = usesHourTtl ? { type: "ephemeral", ttl: "1h" } : { type: "ephemeral" };
  }

  const budget = MAX_CACHE_BREAKPOINTS - (parsed.cache_control != null ? 1 : 0);
  const current = marked();
  let excess = current.length - budget;
  for (const block of current) {
    if (excess <= 0) break;
    if (pinned.includes(block)) continue;
    delete block.cache_control;
    excess--;
  }
}

export function shouldInjectClaudeTools(input: {
  model?: string;
  requestUrl?: string;
  tools?: unknown;
}): boolean {
  if (!shouldUseClaudeToolSchemas({ model: input.model, requestUrl: input.requestUrl })) {
    return false;
  }
  return Array.isArray(input.tools) && input.tools.length > 0;
}

function getToolName(tool: unknown): string | undefined {
  if (!tool || typeof tool !== "object") return undefined;
  const name = (tool as { name?: unknown }).name;
  return typeof name === "string" ? name : undefined;
}

function getToolInputSchema(tool: unknown): Record<string, unknown> | undefined {
  if (!tool || typeof tool !== "object") return undefined;
  const inputSchema = (tool as { input_schema?: unknown }).input_schema;
  if (!inputSchema || typeof inputSchema !== "object" || Array.isArray(inputSchema)) return undefined;
  return inputSchema as Record<string, unknown>;
}

export function getClaudeToolsForActiveOpenCodeTools(
  tools: unknown,
): ToolDefinition[] {
  if (!Array.isArray(tools)) return [];
  const claudeToolsByName = new Map(getClaudeTools().map((tool) => [tool.name, tool]));
  const selectedToolsByName = new Map<string, ToolDefinition>();

  for (const tool of tools) {
    const name = getToolName(tool);
    if (!name) continue;

    const claudeName = TOOL_NAME_MAP[name];
    if (claudeName) {
      const claudeTool = claudeToolsByName.get(claudeName);
      if (!claudeTool) continue;
      selectedToolsByName.set(claudeName, claudeTool);
      continue;
    }

    const inputSchema = getToolInputSchema(tool);
    if (!inputSchema) {
      console.error(
        `[opencode-claude-bridge] Dropping active tool "${name}" — missing or invalid input_schema`,
      );
      continue;
    }

    const description = (tool as { description?: unknown }).description;
    selectedToolsByName.set(name, {
      name,
      description: typeof description === "string" ? description : "",
      input_schema: inputSchema,
    });
  }

  return Array.from(selectedToolsByName.values()).sort((a, b) =>
    a.name.localeCompare(b.name),
  );
}

export function getInboundToolNameMapForActiveOpenCodeTools(
  tools: unknown,
): Record<string, string> {
  if (!Array.isArray(tools)) return {};
  const inboundToolNameMap: Record<string, string> = {};

  for (const tool of tools) {
    const name = getToolName(tool);
    if (!name) continue;
    const claudeName = TOOL_NAME_MAP[name];
    if (claudeName) inboundToolNameMap[claudeName] = name;
  }

  return inboundToolNameMap;
}

const oauthProfileCache = new Map<string, Promise<OAuthProfile | null>>();
const SYSTEM_PROMPT_CACHE_PATH = process.env.ANTHROPIC_SYSTEM_PROMPT_PATH
  || join(process.env.HOME || "", ".cache", "opencode-claude-bridge", "claude-system-prompt.json");

/**
 * Where failed API responses are recorded, next to opencode's own logs.
 * opencode only surfaces a one-line summary of a failed request; the full
 * error body and request id are what a bug report needs.
 */
function getApiErrorLogPath(): string {
  const dataHome = process.env.XDG_DATA_HOME || join(homedir(), ".local", "share");
  return join(dataHome, "opencode", "log", "claude-bridge-api-errors.log");
}

/** Record a failed API response on stderr and in the error log; never throws. */
async function logApiErrorResponse(response: Response, requestUrl: string): Promise<void> {
  try {
    const requestId = response.headers.get("request-id") || response.headers.get("x-request-id");
    const responseBody = await response.clone().text();
    const statusLine = `[opencode-claude-bridge] API error status=${response.status} url=${requestUrl}`
      + (requestId ? ` request-id=${requestId}` : "");

    console.error(statusLine);
    if (responseBody) {
      console.error(`[opencode-claude-bridge] API error response: ${responseBody.slice(0, 8000)}`);
    }

    try {
      const logPath = getApiErrorLogPath();
      mkdirSync(dirname(logPath), { recursive: true });
      const entry = [
        `time=${new Date().toISOString()}`,
        statusLine,
        responseBody ? `response: ${responseBody}` : "",
      ].filter(Boolean).join("\n");
      appendFileSync(logPath, `${entry}\n\n`, { encoding: "utf8", mode: 0o600 });
    } catch (err) {
      console.error(`[opencode-claude-bridge] Failed to write the API error log: ${err}`);
    }
  } catch (err) {
    console.error(`[opencode-claude-bridge] Failed to read the API error response: ${err}`);
  }
}

export type RefreshDeps = {
  /** Claude CLI tokens regardless of expiry, with their store. */
  readCli: () => ClaudeCliTokens | null;
  refresh: (refreshToken: string) => OAuthTokens;
  /** Compare-and-swap write-back; true when the store holds the fresh tokens. */
  writeBack: (source: CredentialSource, spentRefreshToken: string, fresh: OAuthTokens) => boolean;
  warn?: (message: string) => void;
};

/**
 * Layered token refresh: valid Claude CLI access token → stored refresh token
 * → CLI refresh token. Returns the fresh token set, or null when no layer was
 * available; throws the last error when every attempted refresh failed.
 *
 * Claude refresh tokens are single-use, and a credential imported from the
 * CLI shares its refresh token with it. Whenever the token spent is the CLI's,
 * the rotation is written back to the CLI store (compare-and-swap on the spent
 * token) so the CLI isn't left holding a dead token. OpenCode persists the
 * returned tokens itself.
 */
export function refreshCredentialLayered(
  auth: { refresh?: string },
  deps: RefreshDeps,
): OAuthTokens | null {
  const strip = (t: ClaudeCliTokens): OAuthTokens => ({
    access: t.access,
    refresh: t.refresh,
    expires: t.expires,
  });
  const readCli = (): ClaudeCliTokens | null => {
    try {
      return deps.readCli();
    } catch {
      return null;
    }
  };
  // Not a type guard: narrowing on it would turn the invalid branch into `never`.
  const isValid = (t: OAuthTokens | null): boolean => !!t && t.expires > Date.now() + 60_000;

  // Layer 1: the CLI already holds a valid access token — adopt it, no network.
  const cli = readCli();
  if (cli && isValid(cli)) return strip(cli);

  // Layers 2 and 3: stored refresh token, then the CLI's if it differs.
  const candidates = [...new Set([auth.refresh, cli?.refresh].filter((t): t is string => !!t))];
  const errors: string[] = [];
  for (const token of candidates) {
    let fresh: OAuthTokens;
    try {
      fresh = deps.refresh(token);
    } catch (err) {
      errors.push(err instanceof Error ? err.message : String(err));
      // The CLI or another OpenCode may have just rotated this token; adopt
      // its result rather than failing.
      const again = readCli();
      if (again && isValid(again) && again.refresh !== token) return strip(again);
      continue;
    }
    if (cli && token === cli.refresh && !deps.writeBack(cli.source, token, fresh)) {
      deps.warn?.(
        "[opencode-claude-bridge] Refreshed the Claude CLI's token but could not write it back; the Claude CLI may need `claude login`.",
      );
    }
    return fresh;
  }

  if (errors.length > 0 && errors.every((e) => INVALID_GRANT.test(e))) {
    throw new Error(REFRESH_TOKEN_DEAD_MESSAGE);
  }
  if (errors.length > 0) throw new Error(errors[errors.length - 1]);
  return null;
}

const INVALID_GRANT = /\binvalid_grant\b/;

/**
 * `invalid_grant` is permanent: the refresh token was already spent or was
 * revoked, so retrying it can never succeed — only new tokens can.
 */
export const REFRESH_TOKEN_DEAD_MESSAGE =
  "Claude OAuth refresh token is no longer valid (invalid_grant: already used or revoked). Run `claude login` or reconnect 'Claude Pro / Max (OAuth)'.";

/** Build deduplicated beta flags string. */
export function buildBetaFlags(existing: string): string {
  // Preserve SDK betas that enable fields already present in the request body.
  const flags = [
    "claude-code-20250219",
    OAUTH_BETA_FLAG,
    ...BETA_FLAGS.split(","),
    ...existing.split(","),
  ];
  return [...new Set(flags.map((flag) => flag.trim()).filter(Boolean))].join(",");
}

/** Deduplicate repeated Claude Code prefix in a text block. */
function deduplicatePrefix(text: string): string {
  const doubled = `${CLAUDE_PREFIX}\n\n${CLAUDE_PREFIX}`;
  while (text.includes(doubled)) {
    text = text.replace(doubled, CLAUDE_PREFIX);
  }
  return text;
}

export function mapOutboundToolName(name: string | undefined): string | undefined {
  if (!name) return name;
  return TOOL_NAME_MAP[name] || name;
}

function maybeUnquoteText(text: string): string {
  const trimmed = text.trim();
  if (!trimmed.startsWith("\"")) return text;
  try {
    const parsed = JSON.parse(trimmed);
    if (typeof parsed === "string") return parsed;
  } catch {
    // Expected for non-JSON text — don't log.
  }
  return text;
}

/** opencode's synthetic continuation nudge — a content-free assistant turn, safe to drop. */
const OPENCODE_CONTINUATION_NUDGE = "Continue with your tasks.";
/**
 * Appended after any remaining assistant tail so the request ends on a user turn.
 * The Claude subscription endpoint rejects assistant-message prefill
 * ("does not support assistant message prefill. The conversation must end with a user message").
 */
const ASSISTANT_TAIL_USER_CONTINUATION = "Continue.";

// The Claude subscription endpoint (unlike the raw Anthropic API) does NOT support
// assistant-message prefill: the messages array must end with a user turn. Drop
// opencode's content-free continuation nudge, then guarantee a user tail for ANY
// other assistant-tailed request (e.g. a resumed session whose last saved turn was
// the assistant's) by appending a minimal user turn — preserving the assistant
// content instead of discarding it. Previously only the exact nudge string was
// handled, so every other assistant tail hit a 400.
export function stripAssistantPrefillForClaude(
  messages: Array<{ role?: string; content?: unknown }>,
): Array<{ role?: string; content?: unknown }> {
  if (messages.length === 0) return messages;
  let result = messages;
  const last = result[result.length - 1];
  if (
    last?.role === "assistant" &&
    typeof last.content === "string" &&
    last.content.trim() === OPENCODE_CONTINUATION_NUDGE
  ) {
    result = result.slice(0, -1);
  }
  const tail = result[result.length - 1];
  if (tail?.role === "assistant") {
    // Assumes the assistant tail is a final/text turn. A dangling tool_use tail
    // (a turn interrupted between the tool call and its result) would make this
    // appended user turn violate Anthropic's tool_use/tool_result pairing — but
    // that corrupted-resume shape already fails the endpoint's prefill rule too.
    result = [...result, { role: "user", content: ASSISTANT_TAIL_USER_CONTINUATION }];
  }
  return result;
}

/**
 * Rewrite OpenCode mentions to Claude Code. Every path the rewrite alters is
 * recorded in `pathMap` so tool inputs can be translated back to real paths.
 */
export function normalizeSystemBlocks(
  system: Array<{ type?: string; text?: string }>,
  pathMap: PathMap = new Map(),
): Array<{ type?: string; text?: string }> {
  return system.map((item) => {
    if (item.type === "text" && item.text) {
      collectRewrittenPaths(item.text, pathMap);
      return {
        ...item,
        text: deduplicatePrefix(rewriteOpencodeText(item.text)),
      };
    }
    return item;
  });
}

function readCachedClaudePromptCache(): ClaudeSystemPromptCache | null {
  try {
    const raw = readFileSync(SYSTEM_PROMPT_CACHE_PATH, "utf8");
    const parsed = JSON.parse(raw) as ClaudeSystemPromptCache;
    if (!Array.isArray(parsed.system) || parsed.system.length === 0) return null;
    return parsed;
  } catch {
    return null;
  }
}

function getStableDeviceId(): string {
  let who = "unknown";
  try {
    who = `${userInfo().username}@${hostname()}`;
  } catch {
    try {
      who = `${process.env.USER || process.env.USERNAME || "unknown"}@${hostname()}`;
    } catch {}
  }
  return createHash("sha256").update(who).digest("hex");
}

function buildBillingHeader(
  sessionId: string,
  cachedClaudePromptCache: ClaudeSystemPromptCache | null,
  dynamicFingerprint?: string,
): string {
  const cch = BILLING_CCH
    || createHash("sha256").update(sessionId).digest("hex").slice(0, 5);
  // Prefer dynamic fingerprint (computed per-request from first user message)
  // over static cached value, matching Claude Code's actual behavior.
  const suffix = dynamicFingerprint
    || cachedClaudePromptCache?.billing?.ccVersionSuffix
    || CLI_BUILD_ID;
  const ccVersion = cachedClaudePromptCache?.billing?.ccVersion
    || `${getCliVersion()}.${suffix}`;
  const ccEntrypoint = cachedClaudePromptCache?.billing?.ccEntrypoint || ENTRYPOINT;
  return `x-anthropic-billing-header: cc_version=${ccVersion}; cc_entrypoint=${ccEntrypoint}; cch=${cch};`;
}

async function fetchOAuthProfile(accessToken: string): Promise<OAuthProfile | null> {
  const cached = oauthProfileCache.get(accessToken);
  if (cached) return cached;

  const pending = (async () => {
    try {
      const response = await globalThis.fetch(PROFILE_URL, {
        headers: {
          authorization: `Bearer ${accessToken}`,
          "content-type": "application/json",
          "user-agent": getUserAgent(),
          "anthropic-beta": OAUTH_BETA_FLAG,
        },
      });
      if (!response.ok) return null;
      return await response.json() as OAuthProfile;
    } catch {
      return null;
    }
  })();

  oauthProfileCache.set(accessToken, pending);
  return pending;
}

/** Append why the Keychain was unusable, when that's the likely cause. */
export function withKeychainHint(message: string, keychainError = getLastKeychainError()): string {
  return keychainError ? `${message} (Claude CLI credentials: ${keychainError})` : message;
}

function bearerOf(request: Request): string | undefined {
  const auth = request.headers.get("authorization");
  return auth?.startsWith("Bearer ") ? auth.slice(7) : undefined;
}

/**
 * Swap an access token Anthropic already rejected for the Claude CLI's
 * current one. Read-only: nothing is refreshed here.
 */
export function replaceRevokedToken(
  token: string,
  revoked: ReadonlySet<string>,
  getCliTokens: () => { access: string } | null,
): string {
  if (!revoked.has(token)) return token;
  try {
    const cli = getCliTokens();
    if (cli?.access && !revoked.has(cli.access)) return cli.access;
  } catch {}
  return token;
}

/**
 * On a 401, re-send the request once with the Claude CLI's current access
 * token when it differs from the one rejected — the CLI may have rotated the
 * shared credential mid-session. Read-only on credentials: nothing is
 * refreshed here (refresh tokens are single-use; only the integration
 * `refresh` callback rotates them). Returns the original response when no
 * retry applies.
 */
export async function retryUnauthorizedWithCliToken(
  request: Request,
  response: Response,
  deps: {
    getCliTokens: () => { access: string } | null;
    fetch: (request: Request) => Promise<Response>;
  },
): Promise<Response> {
  if (response.status !== 401) return response;
  let cli: { access: string } | null = null;
  try {
    cli = deps.getCliTokens();
  } catch {}
  if (!cli?.access || cli.access === bearerOf(request)) return response;

  const headers = new Headers(request.headers);
  headers.set("authorization", `Bearer ${cli.access}`);
  const body = request.method === "GET" || request.method === "HEAD"
    ? null
    : await request.clone().text();
  const retried = await deps.fetch(
    new Request(request.url, { method: request.method, headers, body, signal: request.signal }),
  );
  await response.body?.cancel().catch(() => {});

  // fetch already decoded the body; drop headers describing the wire encoding.
  const outHeaders = new Headers(retried.headers);
  outHeaders.delete("content-encoding");
  outHeaders.delete("content-length");
  return new Response(retried.body, {
    status: retried.status,
    statusText: retried.statusText,
    headers: outHeaders,
  });
}

// ── Request/response phases (used by the http.request / http.response
// hooks) ───────────────────────────────────────────────────────────

type AnthropicRequestState = {
  sessionId: string;
  deviceId: string;
  cachedClaudePromptCache: ClaudeSystemPromptCache | null;
  cachedClaudeSystem: NonNullable<ClaudeSystemPromptCache["system"]> | null;
};

/** /messages → /v1/messages and ?beta=true, matching Claude Code's URLs. */
function normalizeAnthropicApiUrl(rawUrl: string): string {
  let requestUrl: URL | null = null;
  try {
    requestUrl = new URL(rawUrl);
  } catch {}

  if (requestUrl?.pathname === "/messages") {
    requestUrl.pathname = "/v1/messages";
  }
  if (requestUrl?.pathname === "/v1/messages" && !requestUrl.searchParams.has("beta")) {
    requestUrl.searchParams.set("beta", "true");
  }
  return requestUrl?.toString() ?? rawUrl;
}

/**
 * Whether the bridge should inject adaptive thinking (plus context
 * management and effort) for a model. Haiku 4.x and Sonnet before 4.6
 * reject the field; Opus 4.x, Sonnet ≥ 4.6 and every 5.x family (Opus,
 * Sonnet, Haiku, Fable, Mythos) accept it.
 */
export function supportsAdaptiveThinking(model: unknown): boolean {
  if (typeof model !== "string") return false;
  // Minor is at most two digits so a date suffix (claude-opus-4-20250514)
  // is not mistaken for it.
  const m = model.toLowerCase().match(/claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?!\d)/);
  if (!m) return false;
  const family = m[1];
  const major = Number(m[2]);
  const minor = Number(m[3] ?? 0);
  if (major >= 5) return true;
  if (major !== 4) return false;
  if (family === "opus") return true;
  if (family === "sonnet") return minor >= 6;
  return false;
}

/**
 * Inject adaptive thinking for supported models, request readable thinking
 * text (newer models omit it by default), and force temperature=1 when
 * thinking is on. Returns whether the model supports adaptive thinking.
 */
export function applyThinkingConfig(parsed: any): boolean {
  const supportsThinking = supportsAdaptiveThinking(parsed.model);
  if (!parsed.thinking && supportsThinking) {
    parsed.thinking = { type: "adaptive" };
  }

  const thinkingType = parsed.thinking?.type;
  const thinkingOn = thinkingType === "enabled" || thinkingType === "adaptive";
  if (thinkingOn && parsed.thinking.display === undefined && THINKING_DISPLAY) {
    parsed.thinking.display = THINKING_DISPLAY;
  }

  // Anthropic requires temperature=1 when thinking is enabled/adaptive
  if (thinkingOn && parsed.temperature !== undefined && parsed.temperature !== 1) {
    parsed.temperature = 1;
  }
  return supportsThinking;
}

/**
 * Mutate a parsed /v1/messages body in place to match Claude Code's wire
 * format: adaptive thinking, context management, billing metadata, system
 * prompt shaping, Claude tool schemas, and outbound tool-name/argument
 * translation. Returns the inbound tool-name map to use when translating the
 * response (differs from the static map when Claude schemas were injected).
 * Paths altered by the system-prompt rewrite are added to `opts.pathMap`.
 */
async function transformClaudeRequestBody(
  parsed: any,
  opts: AnthropicRequestState & { requestUrl: string; accessToken: string; pathMap: PathMap },
): Promise<{ inboundToolNameMap: Record<string, string> }> {
  let inboundToolNameMap = INBOUND_TOOL_NAME_MAP;

  const supportsThinking = applyThinkingConfig(parsed);

  parsed.system = toSystemBlocks(parsed.system);
  if (Array.isArray(parsed.messages)) {
    parsed.messages = stripAssistantPrefillForClaude(parsed.messages);
  }
  // context_management and output_config.effort are only
  // supported by thinking-capable models. Sending them to
  // haiku (used for title generation) produces a 400.
  if (supportsThinking) {
    if (!parsed.context_management) {
      parsed.context_management = {
        edits: [{ type: CLEAR_THINKING_TYPE, keep: "all" }],
      };
    }
    if (!parsed.output_config && DEFAULT_EFFORT) {
      parsed.output_config = { effort: DEFAULT_EFFORT };
    }
  }

  const profile = opts.accessToken
    ? await fetchOAuthProfile(opts.accessToken)
    : null;
  if (!parsed.metadata) parsed.metadata = {};
  if (!parsed.metadata.user_id && profile?.account?.uuid) {
    parsed.metadata.user_id = JSON.stringify({
      device_id: opts.deviceId,
      account_uuid: profile.account.uuid,
      session_id: opts.sessionId,
    });
  }

  // Compute dynamic fingerprint from the first user message
  // (matches Claude Code's per-request fingerprint behavior).
  let dynamicFingerprint: string | undefined;
  if (parsed.messages && Array.isArray(parsed.messages)) {
    const firstText = extractFirstUserMessageText(parsed.messages);
    if (firstText) {
      dynamicFingerprint = computeFingerprint(firstText);
    }
  }

  // Inject billing header as first system block (required for OAuth).
  const hasBilling = parsed.system.some(
    (s: { text?: string }) =>
      s.text?.startsWith("x-anthropic-billing-header:"),
  );
  let billingHeader = buildBillingHeader(opts.sessionId, opts.cachedClaudePromptCache, dynamicFingerprint);
  if (!hasBilling) {
    parsed.system.unshift({
      type: "text",
      text: billingHeader,
    });
  } else {
    billingHeader = parsed.system[0]?.text || billingHeader;
  }

  // If we have a locally captured Claude Code system prompt, lead with it but
  // keep OpenCode's system blocks (AGENTS.md, env, skills) after it.
  if (opts.cachedClaudeSystem) {
    const rewritten = rewriteSystemBlocksForModel(
      opts.cachedClaudeSystem,
      typeof parsed.model === "string" ? parsed.model : undefined,
    );
    parsed.system = mergeSystemBlocks(billingHeader, rewritten, parsed.system);
  } else if (parsed.system && Array.isArray(parsed.system)) {
    // Otherwise keep the existing prompt but shape it closer to Claude Code.
    parsed.system = normalizeSystemBlocks(parsed.system, opts.pathMap);
  }
  parsed.system = collapseSystemBlocks(parsed.system);
  // Keep OpenCode's default tool schemas for non-Claude targets.
  // Claude wire schemas are only useful for Anthropic-native
  // requests or Claude-family models on Anthropic-compatible
  // routers such as OpenRouter.
  if (shouldInjectClaudeTools({ model: parsed.model, requestUrl: opts.requestUrl, tools: parsed.tools })) {
    inboundToolNameMap = getInboundToolNameMapForActiveOpenCodeTools(parsed.tools);
    parsed.tools = getClaudeToolsForActiveOpenCodeTools(parsed.tools);
  }
  delete parsed.tool_choice;

  // Normalize message content blocks:
  // - Translate tool names (OpenCode → Claude Code)
  // - Translate tool_use input arguments (camelCase → snake_case)
  // - Clean up text blocks
  // - Hide real paths behind their rewritten form (see path-rewrite.ts)
  if (parsed.messages && Array.isArray(parsed.messages)) {
    // Preserve the tail cache_control breakpoint so text-tailed
    // requests still cache on the subscription route (earlier text
    // blocks are still stripped). See the helper for the rationale;
    // applyCacheBreakpoints below then marks the system prompt and caps
    // the total at 4.
    stripMessageCacheControlPreservingTail(parsed.messages);
    const hidePaths = (text: string) => applyRewrittenPaths(text, opts.pathMap);
    for (const msg of parsed.messages) {
      hideRewrittenPathsInMessage(msg, opts.pathMap);
      if (!Array.isArray(msg.content)) continue;
      for (const block of msg.content) {
        if (block.type === "text" && typeof block.text === "string") {
          block.text = maybeUnquoteText(block.text);
        }
        if (block.type === "tool_use" && block.name) {
          block.name = mapOutboundToolName(block.name);
          // Consolidated OpenCode → Claude argument translation:
          // key renames, Agent/AskUserQuestion/Skill/WebFetch/TodoWrite
          // field bridging. Mirrors translateToolArgsJsonString
          // (inbound) so round-trips preserve meaning. See
          // translateArgsOpencodeToClaude in claude-tools.ts.
          if (block.input && typeof block.input === "object") {
            block.input = translateArgsOpencodeToClaude(
              block.name,
              mapStrings(block.input, hidePaths) as Record<
                string,
                unknown
              >,
            );
          }
        }
      }
    }
  }

  applyCacheBreakpoints(parsed);

  return { inboundToolNameMap };
}

/**
 * Stream a response through the SSE processor so Claude-style tool names and
 * arguments are translated back to OpenCode on assembled content_block_stop
 * payloads. Buffers input_json_delta fragments per content-block index, which
 * avoids chunk-boundary corruption that regex-on-raw-bytes can't handle.
 */
function wrapAnthropicResponseWithSse(
  response: Response,
  inboundToolNameMap: Record<string, string>,
  pathMap: PathMap,
): Response {
  if (!response.body) return response;

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();

  const processor = createSseProcessor({
    inboundToolNameMap,
    translateToolArgs: (json, toolName) =>
      restoreRewrittenPaths(translateToolArgsJsonString(json, toolName), pathMap),
  });

  return new Response(
    new ReadableStream({
      start(controller) {
        // Use start() with an async loop rather than pull():
        // Bun's ReadableStream doesn't reliably re-invoke pull()
        // when the handler resolves without enqueuing (which
        // happens while we're buffering input_json_delta
        // fragments), so pull() can stall the stream.
        (async () => {
          try {
            while (true) {
              const { done, value } = await reader.read();
              if (done) {
                const decodedTail = decoder.decode();
                if (decodedTail) {
                  const out = processor.feedChunk(decodedTail);
                  if (out) controller.enqueue(encoder.encode(out));
                }
                const tail = processor.flush();
                if (tail) controller.enqueue(encoder.encode(tail));
                controller.close();
                return;
              }
              const out = processor.feedChunk(decoder.decode(value, { stream: true }));
              if (out) controller.enqueue(encoder.encode(out));
            }
          } catch (e) {
            controller.error(e);
          }
        })();
      },
    }),
    { status: response.status, statusText: response.statusText, headers: response.headers },
  );
}

// ── Plugin ─────────────────────────────────────────────────────────
// opencode ≥ 2.0 loads plugins through `id` + `setup(ctx)`. The bridge hooks
// into it as follows:
//
//   integration.transform        OAuth method override on `anthropic` with
//                                authorize + refresh callbacks (API keys go
//                                through native /connect untouched)
//   session.hook("context" | "compaction" | "generate" | "title")
//                                Claude Code system prompt prefix
//   session.hook("http.request") header/body/URL rewrite to Claude Code's
//                                wire format
//   session.hook("http.response") SSE tool-name/argument translation back
//                                to OpenCode, failed-response logging
//
// Notes:
//   - No model injection: the models.dev catalog already lists Claude models
//     and a stored OAuth credential activates the provider.
//   - No inline 429 refresh-retry: Claude refresh tokens are single-use, so
//     rotating them anywhere but the integration `refresh` callback (whose
//     result opencode persists) would invalidate the stored token. opencode's
//     native retry policy handles 429 backoff.
//   - No inline 429/529 retry: opencode's own retry loop handles it.
//   - Rewrites apply strictly to HTTPS anthropic.com hosts (plus an explicitly
//     configured HTTPS or loopback ANTHROPIC_BASE_URL), since the session
//     hooks observe every HTTP request for the provider.

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

/**
 * Strictly verify that a request URL targets Anthropic's HTTPS API (or an
 * explicitly configured HTTPS / loopback `ANTHROPIC_BASE_URL` proxy) before
 * attaching an OAuth bearer token or rewriting the payload.
 *
 * Prevents suffix-spoofing (e.g. `evilanthropic.com`) and plaintext HTTP
 * token downgrade.
 */
export function isAnthropicApiUrl(
  url: string,
  configuredBaseUrl: string | undefined = process.env.ANTHROPIC_BASE_URL,
): boolean {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return false;
  }

  const host = parsed.hostname.toLowerCase();
  if (
    parsed.protocol === "https:" &&
    (host === "anthropic.com" || host.endsWith(".anthropic.com"))
  ) {
    return true;
  }

  if (configuredBaseUrl) {
    try {
      const base = new URL(configuredBaseUrl);
      const baseHost = base.hostname.toLowerCase();
      const allowedScheme =
        base.protocol === "https:" ||
        (base.protocol === "http:" && LOOPBACK_HOSTS.has(baseHost));
      if (allowedScheme && parsed.origin === base.origin) {
        return true;
      }
    } catch {}
  }

  return false;
}

type OAuthCredential = {
  type: "oauth";
  methodID: string;
  access: string;
  refresh: string;
  expires: number;
};

type OAuthAuthorization = {
  url: string;
  instructions: string;
  expiresAt?: number;
} & (
  | {
      mode: "auto";
      callback: Promise<OAuthCredential>;
      submit?: (redirect: string) => Promise<void>;
    }
  | {
      mode: "code";
      callback: (code: string) => Promise<OAuthCredential>;
    }
);

type V2ConnectionInfo =
  | { type: "credential"; id: string; label?: string; method?: string }
  | { type: "env"; name: string };

type V2Registration = {
  dispose?: () => Promise<void> | void;
};

// Structural subset of @opencode/plugin's Context (v2.3.x), kept local so the
// published package stays zero-dependency with a self-contained index.d.ts.
export type V2PluginContext = {
  integration: {
    transform: (
      editor: (editor: {
        method: {
          update(registration: {
            integrationID: string;
            method: { id: string; type: "oauth"; label: string };
            authorize: () => Promise<OAuthAuthorization>;
            refresh: (
              credential: OAuthCredential,
            ) => Promise<OAuthCredential>;
          }): void;
        };
      }) => void,
    ) => Promise<V2Registration | void>;
    oauth?: {
      connect: (input: {
        integrationID: string;
        methodID: string;
        label?: string;
      }) => Promise<unknown>;
    };
    connection: {
      active: (integrationID: string) => Promise<V2ConnectionInfo | undefined>;
      resolve: (
        connection: V2ConnectionInfo,
      ) => Promise<
        | {
            type?: string;
            access?: string;
            refresh?: string;
            expires?: number;
            key?: string;
            methodID?: string;
          }
        | undefined
      >;
    };
  };
  session: {
    hook: (
      name: string,
      callback: (event: any) => void | Promise<void>,
      options?: { providerID?: string },
    ) => Promise<V2Registration | void>;
  };
};

export type V2BridgeDeps = {
  getClaudeTokens?: typeof getClaudeTokens;
  refreshTokensLayered?: (auth: { refresh?: string }) => OAuthTokens | null;
  startOAuthCallbackServer?: typeof startOAuthCallbackServer;
  createAuthorizationRequest?: typeof createAuthorizationRequest;
  exchangeCodeForTokens?: typeof exchangeCodeForTokens;
  readCachedClaudePromptCache?: typeof readCachedClaudePromptCache;
  fetchOAuthProfile?: typeof fetchOAuthProfile;
  configuredBaseUrl?: string;
};

const V2_SYSTEM_HOOKS = ["context", "compaction", "generate", "title"] as const;

export function createOpenCodeClaudeBridgeV2(deps: V2BridgeDeps = {}) {
  const readTokens = deps.getClaudeTokens ?? getClaudeTokens;
  const runLayeredRefresh =
    deps.refreshTokensLayered ??
    ((auth: { refresh?: string }) =>
      refreshCredentialLayered(auth, {
        readCli: readClaudeCliTokens,
        refresh: refreshTokens,
        writeBack: writeBackClaudeCredentials,
        warn: (message) => console.error(message),
      }));
  const startCallback = deps.startOAuthCallbackServer ?? startOAuthCallbackServer;
  const createAuthReq = deps.createAuthorizationRequest ?? createAuthorizationRequest;
  const exchangeCode = deps.exchangeCodeForTokens ?? exchangeCodeForTokens;
  const readPromptCache = deps.readCachedClaudePromptCache ?? readCachedClaudePromptCache;
  const getProfile = deps.fetchOAuthProfile ?? fetchOAuthProfile;

  return async function setup(ctx: V2PluginContext): Promise<() => Promise<void>> {
    // Not awaited: a slow registry must never delay startup.
    void refreshCliVersion();
    const sessionId = SESSION_ID || randomUUID();
    const deviceId = getStableDeviceId();
    const cachedClaudePromptCache = readPromptCache();
    const state: AnthropicRequestState = {
      sessionId,
      deviceId,
      cachedClaudePromptCache,
      cachedClaudeSystem: cachedClaudePromptCache?.system || null,
    };

    const registrations: V2Registration[] = [];
    const activeServers = new Set<() => void>();
    const track = (reg: V2Registration | void) => {
      if (reg && typeof reg.dispose === "function") registrations.push(reg);
    };

    // One-shot token handoff used exclusively by startup keychain bootstrap so
    // `oauth.connect` never spawns a callback server or opens a browser.
    let bootstrapTokens: OAuthTokens | null = null;

    // Per-request inbound tool-name map, computed during the request rewrite
    // (differs from the static map when Claude schemas were injected). Keyed
    // weakly on the rewritten Request, which the response event carries.
    // Presence in this map is also what marks a request as OAuth-rewritten,
    // so concurrent API-key traffic can't flip a shared flag.
    const inboundMaps = new WeakMap<Request, Record<string, string>>();
    // Access tokens Anthropic answered 401 for while the CLI held a working
    // one. OpenCode keeps sending its stored token until its expiry triggers a
    // refresh, so later requests swap it up front instead of paying a 401 +
    // retry each time.
    const revokedTokens = new Set<string>();
    // Paths altered by the system-prompt rewrite, accumulated for the session
    // (entries are deterministic, so concurrent requests can share it).
    const pathMap: PathMap = new Map();

    const toOAuthCredential = (tokens: OAuthTokens): OAuthCredential => ({
      type: "oauth",
      methodID: "oauth",
      access: tokens.access,
      refresh: tokens.refresh,
      expires: Math.trunc(tokens.expires),
    });

    /**
     * Resolve whether Anthropic is currently operating in OAuth mode and, if
     * so, return the access token to use. Strictly returns null whenever an
     * API key (`env` connection, `key` credential, or `x-api-key` header) is
     * active so API-key users are never hijacked by a local Claude CLI login.
     */
    async function resolveAccessToken(request?: Request): Promise<string | null> {
      const authHeader = request?.headers?.get?.("authorization");
      const hasBearer =
        typeof authHeader === "string" &&
        authHeader.startsWith("Bearer ") &&
        authHeader.length > 7;
      const hasApiKeyHeader = Boolean(request?.headers?.get?.("x-api-key"));

      let activeConnection: V2ConnectionInfo | undefined;
      try {
        activeConnection = await ctx.integration.connection.active("anthropic");
      } catch {
        activeConnection = undefined;
      }

      if (activeConnection) {
        // Explicit env var (e.g. ANTHROPIC_API_KEY) — never hijack with OAuth.
        if (activeConnection.type === "env") {
          return null;
        }
        try {
          const credential = await ctx.integration.connection.resolve(activeConnection);
          if (!credential) {
            // Credential exists but couldn't resolve — fall back to request Bearer only.
            return hasBearer ? authHeader.slice(7) : null;
          }
          if (credential.type !== "oauth") {
            // Stored API key or external credential — passthrough untouched.
            return null;
          }
          if (hasBearer) {
            return authHeader.slice(7);
          }
          if (
            credential.access &&
            (typeof credential.expires !== "number" ||
              credential.expires === 0 ||
              credential.expires > Date.now())
          ) {
            return credential.access;
          }
          return null;
        } catch {
          return hasBearer ? authHeader.slice(7) : null;
        }
      }

      // No active integration connection.
      // Respect an explicit x-api-key header (e.g. custom provider config).
      if (hasApiKeyHeader && !hasBearer) {
        return null;
      }
      if (hasBearer) {
        return authHeader.slice(7);
      }

      // Fallback when no connection or API key exists at all: read valid
      // non-expired Claude CLI keychain tokens without rotating refresh tokens.
      try {
        const tokens = readTokens();
        if (tokens?.access && tokens.expires > Date.now()) return tokens.access;
      } catch {}
      return null;
    }

    // ── Auth: register the `oauth` method on the `anthropic` integration so
    // `/connect`, startup keychain sync, and automatic refresh all go through
    // the bridge's layered refresh and persist credentials atomically.
    track(
      await ctx.integration.transform((editor) => {
        editor.method.update({
          integrationID: "anthropic",
          method: { id: "oauth", type: "oauth", label: "Claude Pro / Max (OAuth)" },
          async authorize(): Promise<OAuthAuthorization> {
            // 1. Startup keychain bootstrap handoff (one-shot, no browser/server)
            if (bootstrapTokens) {
              const tokens = bootstrapTokens;
              bootstrapTokens = null;
              return {
                url: "",
                instructions: "Connected via Claude CLI keychain.",
                mode: "auto",
                callback: Promise.resolve(toOAuthCredential(tokens)),
              };
            }

            // 2. Interactive fast-path: auto-bootstrap from Claude CLI keychain
            try {
              const tokens = readTokens();
              if (tokens) {
                return {
                  url: "",
                  instructions:
                    "Connected via Claude CLI keychain — no browser needed.",
                  mode: "auto",
                  callback: Promise.resolve(toOAuthCredential(tokens)),
                };
              }
            } catch {}

            const keychainError = getLastKeychainError();
            const keychainNote = keychainError
              ? `Claude CLI credentials unavailable: ${keychainError}.\n\n`
              : "";

            // 3. Localhost PKCE callback server with v2-native `mode: "auto"`
            // and `submit` paste support (for SSH/remote environments).
            // OpenCode's client handles opening `url`, so we do NOT invoke
            // `openBrowser` here (avoids duplicate tabs and remote failures).
            let callbackServer: Awaited<ReturnType<typeof startCallback>> | null = null;
            try {
              callbackServer = await startCallback();
            } catch (err) {
              console.error(`[opencode-oauth] Failed to start callback server: ${err}`);
            }

            if (callbackServer) {
              const server = callbackServer;
              const redirectUri = `http://localhost:${server.port}/callback`;
              activeServers.add(server.close);
              const callback = (async () => {
                try {
                  const code = await server.waitForCode();
                  const tokens = exchangeCode(code, server.verifier, {
                    redirectUri,
                    state: server.state,
                  });
                  return toOAuthCredential(tokens);
                } finally {
                  activeServers.delete(server.close);
                  server.close();
                }
              })();
              return {
                url: server.url,
                instructions: `${keychainNote}Complete authorization in your browser. If the redirect cannot reach this machine, paste the full redirect URL from your browser's address bar.`,
                mode: "auto",
                callback,
                submit: async (redirect: string) => {
                  server.submitRedirect(redirect);
                },
              };
            }

            // 4. Fallback: environments where localhost binding is unavailable.
            const { url, verifier, state: oauthState } = createAuthReq();
            return {
              url,
              instructions: `${keychainNote}After authorizing in your browser, paste the authorization code below:\n${url}`,
              mode: "code",
              callback: async (rawInput: string) => {
                const trimmed = rawInput.trim();
                let code: string;
                if (/^https?:\/\//i.test(trimmed)) {
                  const parsed = parseOAuthRedirect(trimmed, oauthState);
                  if ("error" in parsed) {
                    throw new Error(`OAuth error: ${parsed.error}`);
                  }
                  code = parsed.code;
                } else {
                  // Claude's manual copy page gives `code#state`.
                  const parsed = parseAuthCode(trimmed);
                  if (parsed.state && !safeEqual(parsed.state, oauthState)) {
                    throw new Error("OAuth error: Invalid OAuth state.");
                  }
                  code = parsed.code;
                }
                if (!code) {
                  throw new Error("No authorization code received");
                }
                return toOAuthCredential(
                  exchangeCode(code, verifier, { redirectUri: MANUAL_REDIRECT_URL, state: oauthState }),
                );
              },
            };
          },
          async refresh(credential) {
            // Layered refresh (keychain → stored → CLI). MUST return a promise:
            // opencode awaits it and persists the resolved credential under a
            // cross-process lock. Never refresh outside this callback — Claude
            // refresh tokens are single-use; spending the CLI's token writes
            // the rotation back.
            let fresh: OAuthTokens | null;
            try {
              fresh = runLayeredRefresh(credential);
            } catch (err) {
              throw new Error(withKeychainHint(err instanceof Error ? err.message : String(err)));
            }
            if (!fresh) {
              throw new Error(
                withKeychainHint(
                  "All Claude OAuth refresh layers failed. Run `claude login` or reconnect 'Claude Pro / Max (OAuth)'.",
                ),
              );
            }
            return toOAuthCredential(fresh);
          },
        });
      }),
    );

    // ── Seamless zero-config keychain bootstrap ──
    // OpenCode v2 only exposes catalog providers with at least one connection.
    // When no Anthropic connection exists yet (neither stored credential nor
    // ANTHROPIC_API_KEY env var) and the user already ran `claude login`,
    // persist the keychain credential once via our registered OAuth method so
    // Anthropic appears immediately without requiring `/connect`.
    if (ctx.integration.oauth?.connect) {
      try {
        const existing = await ctx.integration.connection.active("anthropic");
        if (!existing) {
          const tokens = readTokens();
          if (tokens) {
            bootstrapTokens = tokens;
            try {
              await ctx.integration.oauth.connect({
                integrationID: "anthropic",
                methodID: "oauth",
                label: "Claude CLI",
              });
            } finally {
              bootstrapTokens = null;
            }
          }
        }
      } catch (err) {
        console.error(`[opencode-claude-bridge] Keychain bootstrap skipped: ${err}`);
      }
    }

    // ── System prompt prefix ──
    // Registered on all four session request kinds so primary turns,
    // compaction, generate, and title requests all get it — gated on OAuth
    // mode so API-key traffic keeps an unmodified system prompt.
    const prependClaudePrefix = async (event: {
      system: Array<{ type?: string; text?: string; [k: string]: unknown }>;
    }) => {
      if (!(await resolveAccessToken())) return;
      if (
        event.system.some(
          (s) => typeof s?.text === "string" && s.text.includes(CLAUDE_PREFIX),
        )
      ) {
        return;
      }
      if (event.system.length > 0 && event.system[0]?.type === "text") {
        event.system[0] = {
          ...event.system[0],
          text: `${CLAUDE_PREFIX}\n\n${event.system[0].text ?? ""}`,
        };
      } else {
        event.system.unshift({ type: "text", text: CLAUDE_PREFIX });
      }
    };

    for (const hookName of V2_SYSTEM_HOOKS) {
      track(
        await ctx.session.hook(hookName, prependClaudePrefix, {
          providerID: "anthropic",
        }),
      );
    }

    // ── Wire rewrite (request phase) ──
    track(
      await ctx.session.hook(
        "http.request",
        async (event: { request: Request }) => {
          const request = event.request;
          if (!isAnthropicApiUrl(request.url, deps.configuredBaseUrl)) return;
          let accessToken = await resolveAccessToken(request);
          if (!accessToken) return; // API-key or unauthenticated — passthrough
          accessToken = replaceRevokedToken(accessToken, revokedTokens, readTokens);

          try {
            // ── Headers ──
            const headers = new Headers(request.headers);
            headers.set("authorization", `Bearer ${accessToken}`);
            headers.delete("x-api-key");
            headers.delete("x-session-affinity");
            headers.delete("x-session-id");
            if (!headers.has("accept")) headers.set("accept", "application/json");
            headers.set("user-agent", getUserAgent());
            headers.set("x-app", "cli");
            headers.set("x-claude-code-session-id", sessionId);
            headers.set("x-client-request-id", randomUUID());
            headers.set("anthropic-version", ANTHROPIC_VERSION);
            headers.set("anthropic-dangerous-direct-browser-access", "true");
            for (const [k, v] of Object.entries(STAINLESS_HEADERS)) headers.set(k, v);
            if (!headers.has("x-stainless-retry-count")) headers.set("x-stainless-retry-count", "0");
            if (!headers.has("x-stainless-timeout")) headers.set("x-stainless-timeout", "600");
            headers.set("anthropic-beta", buildBetaFlags(headers.get("anthropic-beta") || ""));

            // ── Body ──
            let body: string | null = null;
            let inboundToolNameMap = INBOUND_TOOL_NAME_MAP;
            if (request.method !== "GET" && request.method !== "HEAD") {
              try {
                body = await request.clone().text();
              } catch {
                body = null;
              }
            }
            if (body) {
              try {
                const parsed = JSON.parse(body);
                const profile = await getProfile(accessToken);
                if (!parsed.metadata) parsed.metadata = {};
                if (!parsed.metadata.user_id && profile?.account?.uuid) {
                  parsed.metadata.user_id = JSON.stringify({
                    device_id: state.deviceId,
                    account_uuid: profile.account.uuid,
                    session_id: state.sessionId,
                  });
                }
                const result = await transformClaudeRequestBody(parsed, {
                  ...state,
                  requestUrl: request.url,
                  accessToken: "", // profile already populated above via injectable getProfile
                  pathMap,
                });
                inboundToolNameMap = result.inboundToolNameMap;
                body = JSON.stringify(parsed);
              } catch {}
            }

            const finalUrl = normalizeAnthropicApiUrl(request.url);
            const rewritten = new Request(finalUrl, {
              method: request.method,
              headers,
              ...(body !== null ? { body } : {}),
              signal: request.signal,
            });
            inboundMaps.set(rewritten, inboundToolNameMap);
            event.request = rewritten;
          } catch (err) {
            console.error(`[opencode-claude-bridge] request rewrite failed, sending original: ${err}`);
          }
        },
        { providerID: "anthropic" },
      ),
    );

    // ── SSE tool-name/argument translation & error logging (response phase) ──
    track(
      await ctx.session.hook(
        "http.response",
        async (event: { request: Request; response: Response }) => {
          // Fallback to our session header covers another plugin replacing the
          // rewritten Request object after us.
          const inboundToolNameMap =
            inboundMaps.get(event.request) ??
            (event.request.headers.get("x-claude-code-session-id") === state.sessionId
              ? INBOUND_TOOL_NAME_MAP
              : undefined);
          if (!inboundToolNameMap) return; // Not OAuth-rewritten — passthrough
          if (event.response.status === 401) {
            try {
              const retried = await retryUnauthorizedWithCliToken(event.request, event.response, {
                getCliTokens: readTokens,
                fetch: (request) => globalThis.fetch(request),
              });
              if (retried !== event.response) {
                const rejected = bearerOf(event.request);
                if (rejected && retried.status !== 401) revokedTokens.add(rejected);
                event.response = retried;
              }
            } catch (err) {
              console.error(`[opencode-claude-bridge] 401 retry failed: ${err}`);
            }
          }
          if (!event.response.ok) {
            await logApiErrorResponse(event.response, event.request.url);
          }
          try {
            event.response = wrapAnthropicResponseWithSse(event.response, inboundToolNameMap, pathMap);
          } catch (err) {
            console.error(`[opencode-claude-bridge] response wrap failed: ${err}`);
          }
        },
        { providerID: "anthropic" },
      ),
    );

    return async () => {
      for (const close of activeServers) {
        try {
          close();
        } catch {}
      }
      activeServers.clear();
      for (const reg of registrations.splice(0).reverse()) {
        try {
          await reg.dispose?.();
        } catch {}
      }
    };
  };
}

const OpenCodeClaudeBridgeV2 = {
  setup: createOpenCodeClaudeBridgeV2(),
};

/**
 * opencode plugin module.
 *
 * `id` + `setup` is the entrypoint opencode ≥ 2.0 requires. A bare function
 * default export makes loaders fall back to
 * their legacy path, which treats every named export of this module as a
 * plugin factory and invokes it with `(input, options)` — crashing on the
 * helpers exported here for tests.
 */
export default {
  id: PLUGIN_ID,
  setup: OpenCodeClaudeBridgeV2.setup,
};
