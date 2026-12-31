import { ApiError, type FeedEvent } from "@/lib/api";

const RETRY_MS = 1000; // doubles per failed try
const RETRY_MAX_MS = 15_000;
const MAX_BATCH = 100; // the server's limit per request
const MAX_PENDING = 200; // in a long outage the oldest go first
/** Failures shorter than this stay invisible: the hosted API turns requests away when busy. */
export const NOTICE_AFTER_MS = 2500;

/** Worth sending again: no answer, throttled or a server fault. Any other answer is final. */
const isTransient = (e: unknown) =>
  !(e instanceof ApiError) || e.status === null || e.status === 429 || e.status >= 500;

// Not crypto.randomUUID: a phone testing over http://<LAN IP> doesn't have it.
const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;

/** Events waiting to reach the server: sent oldest first, one request at a time, and kept until
 * accepted. Each has an id, so a resend whose first try did arrive is counted once. */
export class Outbox {
  private pending: FeedEvent[] = [];
  private running: Promise<void> | null = null;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private failures = 0;
  private failingSince = 0;

  constructor(
    private readonly post: (events: FeedEvent[]) => Promise<unknown>,
    private readonly onError: (message: string | null) => void,
  ) {}

  /** Resolves once the events are delivered or a try failed; retries go on in the background. */
  add(events: FeedEvent[]): Promise<void> {
    const stamped = events.map((e) => ({ ...e, id: newId() }));
    this.pending = [...this.pending, ...stamped].slice(-MAX_PENDING);
    return this.flush();
  }

  /** Stops the scheduled retry (the feed was closed). */
  stop() {
    clearTimeout(this.timer);
  }

  private flush(): Promise<void> {
    clearTimeout(this.timer);
    return (this.running ??= this.drain());
  }

  private async drain() {
    while (this.pending.length > 0) {
      const batch = this.nextBatch();
      const startedAt = performance.now();
      try {
        await this.post(batch);
      } catch (e) {
        if (isTransient(e)) {
          this.retryLater((e as Error).message, startedAt);
          break;
        }
        // Refused for good: resending can't help, and keeping it would block the rest.
        console.error("events refused by the server", e);
      }
      this.pending = this.pending.filter((e) => !batch.includes(e));
      this.failures = 0;
      this.onError(null);
    }
    this.running = null;
  }

  /** The oldest events that share a session: an expired session fails only its own events. */
  private nextBatch(): FeedEvent[] {
    const sid = this.pending[0].session_id;
    const end = this.pending.findIndex((e) => e.session_id !== sid);
    return this.pending.slice(0, Math.min(end < 0 ? this.pending.length : end, MAX_BATCH));
  }

  private retryLater(message: string, startedAt: number) {
    if (this.failures === 0) this.failingSince = startedAt;
    if (performance.now() - this.failingSince >= NOTICE_AFTER_MS) this.onError(message);
    const wait = Math.min(RETRY_MS * 2 ** this.failures, RETRY_MAX_MS);
    this.failures += 1;
    this.timer = setTimeout(() => void this.flush(), wait);
  }
}
