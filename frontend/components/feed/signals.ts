// Mirrors backend pulse/stream/events.py derive_signals (PRD §6.6) for the on-screen log only;
// the server derives the training labels itself from watch_ms.
const SKIP_BELOW_MS = 1500;
const LONG_VIEW_MS = 5000;
const LONG_VIEW_FRACTION = 0.7;

export type Signal = "skip" | "view" | "long view" | "like";

export function signalFor(watchMs: number, durationS: number): Signal {
  if (watchMs < SKIP_BELOW_MS) return "skip";
  return watchMs >= Math.min(LONG_VIEW_MS, LONG_VIEW_FRACTION * durationS * 1000)
    ? "long view"
    : "view";
}
