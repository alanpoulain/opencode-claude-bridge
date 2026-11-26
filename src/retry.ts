/**
 * Retry policy for the OAuth token endpoint. Pure, so it can be tested
 * without a network. Messages API retries are left to opencode.
 */

/** Statuses the bridge retries itself: rate limited, and overloaded. */
export const RETRYABLE_STATUSES = new Set([429, 529]);

/**
 * Longest wait the bridge sits through before retrying. A longer requested
 * wait (a usage limit that resets in hours) is handed straight back to the
 * caller rather than stalling opencode.
 */
export const MAX_RETRY_DELAY_MS = 10_000;

function getOverloadedBackoffMs(attempt: number): number {
  return Math.min(2000 * 2 ** attempt, 8000);
}

/**
 * Delay before retry `attempt` (0-based) of the token endpoint, which reports
 * its requested wait as `retry_after` seconds in the JSON body. Null when that
 * wait is longer than the bridge should absorb — the token request is a
 * blocking call, so a long sleep would stall opencode entirely.
 */
export function getTokenRetryDelayMs(
  status: number,
  body: string,
  attempt: number,
  random = Math.random(),
): number | null {
  let requestedMs: number | null = null;
  try {
    const parsed = JSON.parse(body) as {
      retry_after?: number | string;
      error?: { retry_after?: number | string };
    };
    const seconds = Number(parsed.retry_after ?? parsed.error?.retry_after);
    if (Number.isFinite(seconds) && seconds >= 0) requestedMs = seconds * 1000;
  } catch {}

  const delayMs = requestedMs
    ?? (status === 529
      ? getOverloadedBackoffMs(attempt)
      : 1000 * 2 ** attempt + random * 1000);
  return delayMs > MAX_RETRY_DELAY_MS ? null : delayMs;
}
