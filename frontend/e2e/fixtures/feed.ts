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

/** The video id on screen, once exactly one card is shown and it has stopped moving. */
export async function cardId(page: Page): Promise<number> {
  // One atomic read in the page: a card leaving or sliding in (~1 s) makes this null. A card's box
  // (for hover, wheel and touch) is only right once it sits flush with its frame.
  const read = () =>
    page.evaluate(() => {
      const cards = document.querySelectorAll('[data-testid="video-card"]');
      if (cards.length !== 1) return null;
      const [c, f] = [
        cards[0].getBoundingClientRect(),
        cards[0].parentElement!.getBoundingClientRect(),
      ];
      if (Math.abs(c.top - f.top) > 1 || Math.abs(c.height - f.height) > 1) return null;
      return Number(cards[0].getAttribute("aria-label")!.match(/Video (\d+)/)![1]);
    });
  await expect.poll(read).not.toBeNull();
  return (await read())!;
}

/** Waits until a single, different card is on screen and returns its id. */
export async function nextCard(page: Page, from: number): Promise<number> {
  await expect.poll(() => cardId(page)).not.toBe(from);
  return cardId(page);
}

/** Waits for the card on screen to become `id`. */
export async function cardIs(page: Page, id: number) {
  await expect.poll(() => cardId(page)).toBe(id);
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

/** One trackpad flick: rises to a peak, then decaying momentum over ~1 s. */
export async function trackpadFlick(page: Page, dir: 1 | -1) {
  for (let i = 0; i < 40; i++) {
    await page.mouse.wheel(0, dir * Math.max(2, 60 * Math.exp(-i / 8)));
    await page.waitForTimeout(30); // input pacing, not a readiness wait
  }
}

export async function hoverCard(page: Page) {
  await cardId(page);
  const box = (await page.getByTestId("video-card").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
}
