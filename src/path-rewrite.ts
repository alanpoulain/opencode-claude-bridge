/**
 * The outbound system prompt has "opencode" rewritten to "claude", paths
 * included (/tmp/opencode → /tmp/claude, ~/.config/opencode → ~/.claude).
 * Those rewritten paths don't exist on disk, so every path the rewrite
 * touched is recorded and restored in the model's tool inputs, and the
 * reverse is applied to tool inputs replayed in the history.
 */

/** Rewritten path → original path. */
export type PathMap = Map<string, string>;

const PATH_TOKEN = /(?<![\w.~/-])(?:~|\.{1,2})?\/[^\s"'`<>()[\]{},;|&]+/g;

export function rewriteOpencodeText(text: string): string {
  return text
    .replace(/OpenCode/g, "Claude Code")
    .replace(/\/\.config\/opencode/g, "/.claude")
    .replace(/opencode/gi, "claude");
}

/** Record every path in `text` that rewriteOpencodeText alters. */
export function collectRewrittenPaths(text: string, into: PathMap = new Map()): PathMap {
  for (const match of text.matchAll(PATH_TOKEN)) {
    const original = match[0].replace(/[.:]+$/, "");
    if (!/opencode/i.test(original)) continue;
    const rewritten = rewriteOpencodeText(original);
    if (rewritten !== original) into.set(rewritten, original);
  }
  return into;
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
