import { expect, type Page, type Request } from "@playwright/test";
import type { Card } from "../../lib/api";

/** Requests to the test API (scripts/e2e-api.sh). */
export const API = /127\.0\.0\.1:8100\//;
export const API_URL = "http://127.0.0.1:8100";

export type SentEvent = {
  session_id: string;
  video_id: number;
  type: string;
  watch_ms?: number;
  ts: number;
};

// Pages whose clock is frozen (freezeClock): their time moves only when a helper steps it.
const frozen = new WeakSet<Page>();
const POLL_STEP_MS = 16; // page time a frozen-clock wait advances per look: one frame

/** Freezes the page's clock before it loads. Watch time is page time, so a test whose claim
 * depends on dwell ("a quick swipe is a skip") no longer depends on how fast the runner is: the
 * waits below step the clock by fixed amounts instead. Call before openFeed. */
export async function freezeClock(page: Page) {
  const t0 = new Date("2026-01-01T00:00:00Z").getTime();
  await page.clock.install({ time: t0 });
  await page.clock.pauseAt(t0 + 1000);
  frozen.add(page);
}

// A frozen page only moves when we look, so look often; real time between looks is irrelevant.
const pollOpts = (page: Page) => (frozen.has(page) ? { intervals: [10], timeout: 30_000 } : {});

/** Lets `ms` of page time pass: stepped on a frozen clock, waited out otherwise. */
export const pass = (page: Page, ms: number) =>
  frozen.has(page) ? page.clock.runFor(ms) : page.waitForTimeout(ms);

/** The video id on screen, once exactly one card is shown and it has stopped moving. */
export async function cardId(page: Page): Promise<number> {
  // One atomic read in the page: a card leaving or sliding in (~1 s) makes this null. A card's box
  // (for hover, wheel and touch) is only right once it sits flush with its frame.
  const read = async () => {
    if (frozen.has(page)) await page.clock.runFor(POLL_STEP_MS); // let the card animate
    return page.evaluate(() => {
      const cards = document.querySelectorAll('[data-testid="video-card"]');
      if (cards.length !== 1) return null;
      const [c, f] = [
        cards[0].getBoundingClientRect(),
        cards[0].parentElement!.getBoundingClientRect(),
      ];
      if (Math.abs(c.top - f.top) > 1 || Math.abs(c.height - f.height) > 1) return null;
      return Number(cards[0].getAttribute("aria-label")!.match(/Video (\d+)/)![1]);
    });
  };
  // Return what the successful look saw: a second read can land mid-change and see no card.
  let id: number | null = null;
  await expect.poll(async () => (id = await read()), pollOpts(page)).not.toBeNull();
  return id!;
}

/** Waits until a single, different card is on screen and returns its id. */
export async function nextCard(page: Page, from: number): Promise<number> {
  await expect.poll(() => cardId(page), pollOpts(page)).not.toBe(from);
  return cardId(page);
}

/** Waits for the card on screen to become `id`. */
export async function cardIs(page: Page, id: number) {
  await expect.poll(() => cardId(page), pollOpts(page)).toBe(id);
}

/** Opens the feed and records every event batch the page posts. */
export async function openFeed(page: Page) {
  const events: SentEvent[] = [];
  const recommends: URL[] = [];
  const cards = new Map<number, Card>(); // every card the API ranked, by id
  const rankings: { sid: string; ids: number[] }[] = [];
  page.on("response", async (r) => {
    if (!API.test(r.url()) || !r.url().includes("/recommend?") || !r.ok()) return;
    const list = (await r.json().catch(() => [])) as Card[];
    list.forEach((c) => cards.set(c.video_id, c));
    rankings.push({
      sid: new URL(r.url()).searchParams.get("session_id")!,
      ids: list.map((c) => c.video_id),
    });
  });
  page.on("request", (r: Request) => {
    if (!API.test(r.url())) return;
    if (r.url().endsWith("/events") && r.method() === "POST") {
      events.push(...(r.postDataJSON() as { events: SentEvent[] }).events);
    }
    if (r.url().includes("/recommend?")) recommends.push(new URL(r.url()));
  });
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.goto("/");
  const first = await cardId(page);
  return { events, recommends, errors, first, cards, rankings };
}

export const likeButton = (page: Page) => page.getByRole("button", { name: /^Like/ });

/** Wheel events 30 ms apart, fired inside the page at the point a pointer resting on the card
 * would hit (where the OS would send them). The app tells gestures apart by timing (250 ms of quiet
 * = a new one), and one driver round trip per event took over 250 ms on a loaded CI runner: one
 * flick then read as many. In-page timing keeps the gaps real (max 58 ms at 6x CPU throttling). */
const pointer = new WeakMap<Page, { x: number; y: number }>();
export async function wheelSeq(page: Page, deltas: number[]) {
  if (!pointer.has(page)) {
    await cardId(page); // settled, so its center is the frame's center (the frame never moves)
    const b = (await page.getByTestId("video-card").boundingBox())!;
    pointer.set(page, { x: b.x + b.width / 2, y: b.y + b.height / 2 });
  }
  await page.evaluate(
    async ({ ds, x, y }) => {
      for (const d of ds) {
        const at = document.elementFromPoint(x, y)!;
        at.dispatchEvent(new WheelEvent("wheel", { deltaY: d, bubbles: true, cancelable: true }));
        await new Promise((done) => setTimeout(done, 30)); // input pacing, not a readiness wait
      }
    },
    { ds: deltas, ...pointer.get(page)! },
  );
}

/** One trackpad flick: a push and a decaying momentum tail. */
export const trackpadFlick = (page: Page, dir: 1 | -1) =>
  wheelSeq(
    page,
    Array.from({ length: 40 }, (_, i) => dir * Math.max(2, 60 * Math.exp(-i / 8))),
  );

/** A quick flick that ramps up, for flicks that start inside the last one's momentum. */
export const quickFlick = (page: Page) =>
  wheelSeq(
    page,
    Array.from({ length: 12 }, (_, i) => (i < 3 ? 30 * (i + 1) : 90 * Math.exp(-(i - 3) / 4))),
  );

export async function hoverCard(page: Page) {
  await cardId(page);
  const box = (await page.getByTestId("video-card").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
}
