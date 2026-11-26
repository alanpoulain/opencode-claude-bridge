/**
 * The outbound system prompt has "opencode" rewritten to "claude", paths
 * included (/tmp/opencode → /tmp/claude, ~/.config/opencode → ~/.claude).
 * Those rewritten paths don't exist on disk, so every path the rewrite
 * touched is recorded and restored in the model's tool inputs, and the
 * reverse is applied to the history (tool inputs, tool results and text)
 * so real paths never reach the model.
 */

import { homedir } from "node:os";

/** Rewritten path → original path. */
export type PathMap = Map<string, string>;

const PATH_TOKEN = /(?<![\w.~/-])(?:~|\.{1,2})?\/[^\s"'`<>()[\]{},;|&]+/g;

export function rewriteOpencodeText(text: string): string {
  return text
    .replace(/OpenCode/g, "Claude Code")
    .replace(/\/\.config\/opencode/g, "/.claude")
    .replace(/opencode/gi, "claude");
}

/**
 * Record every path in `text` that rewriteOpencodeText alters. Absolute paths
 * under the home directory or `cwd` are also recorded in their `~/` and
 * relative forms, since tool output (e.g. edit titles) often uses those.
 */
export function collectRewrittenPaths(
  text: string,
  into: PathMap = new Map(),
  bases: { home?: string; cwd?: string } = { home: homedir(), cwd: process.cwd() },
): PathMap {
  for (const match of text.matchAll(PATH_TOKEN)) {
    const original = match[0].replace(/[.:]+$/, "");
    if (!/opencode/i.test(original)) continue;
    const rewritten = rewriteOpencodeText(original);
    if (rewritten === original) continue;
    into.set(rewritten, original);
    for (const [from, to] of shortForms(original, rewritten, bases)) into.set(to, from);
  }
  return into;
}

function shortForms(
  original: string,
  rewritten: string,
  { home, cwd }: { home?: string; cwd?: string },
): Array<[original: string, rewritten: string]> {
  const forms: Array<[string, string]> = [];
  const strip = (base: string | undefined, prefix: string) => {
    if (!base) return;
    const dir = base.endsWith("/") ? base : `${base}/`;
    if (original.startsWith(dir) && rewritten.startsWith(dir)) {
      forms.push([prefix + original.slice(dir.length), prefix + rewritten.slice(dir.length)]);
    }
  };
  strip(home, "~/");
  strip(cwd, "");
  return forms;
}

/**
 * Replace each `from` path in `text` with its `to` counterpart, longest first,
 * only at path boundaries (`/tmp/claude` matches `/tmp/claude/x`, never
 * `/tmp/claudex` nor `/var/tmp/claude`).
 */
function replacePaths(text: string, pairs: Array<[from: string, to: string]>): string {
  if (pairs.length === 0) return text;
  const sorted = [...pairs].sort(([a], [b]) => b.length - a.length);
  const byFrom = new Map(sorted);
  const alternation = sorted
    .map(([from]) => from.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  const pattern = new RegExp(`(?<![\\w.~/-])(?:${alternation})(?![\\w-]|\\.[\\w-])`, "g");
  return text.replace(pattern, (from) => byFrom.get(from) ?? from);
}

/** Rewritten → original, for tool inputs coming back from the model. */
export function restoreRewrittenPaths(text: string, map: PathMap): string {
  return replacePaths(text, [...map.entries()]);
}

/** Original → rewritten, for tool inputs replayed in the history. */
export function applyRewrittenPaths(text: string, map: PathMap): string {
  return replacePaths(text, [...map.entries()].map(([rewritten, original]) => [original, rewritten]));
}

/**
 * Original → rewritten in a message's text and tool_result content, in place,
 * so file contents, tool titles and injected reminders don't leak real paths.
 * tool_use inputs are handled by the caller alongside argument translation.
 */
export function hideRewrittenPathsInMessage(msg: { content?: unknown }, map: PathMap): void {
  if (map.size === 0) return;
  const hide = (text: string) => applyRewrittenPaths(text, map);
  if (typeof msg.content === "string") {
    msg.content = hide(msg.content);
    return;
  }
  if (!Array.isArray(msg.content)) return;
  for (const block of msg.content) {
    if (block?.type === "text" && typeof block.text === "string") {
      block.text = hide(block.text);
    } else if (block?.type === "tool_result") {
      if (typeof block.content === "string") {
        block.content = hide(block.content);
      } else if (Array.isArray(block.content)) {
        for (const part of block.content) {
          if (part?.type === "text" && typeof part.text === "string") part.text = hide(part.text);
        }
      }
    }
  }
}

/** Apply `rewrite` to every string nested in a JSON-like value. */
export function mapStrings(value: unknown, rewrite: (text: string) => string): unknown {
  if (typeof value === "string") return rewrite(value);
  if (Array.isArray(value)) return value.map((item) => mapStrings(item, rewrite));
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, mapStrings(item, rewrite)]),
    );
  }
  return value;
}
