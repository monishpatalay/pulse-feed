// Suite 08: queue order, swipe-back, stale rankings and slow requests (real API + page.route).
import { expect, test } from "@playwright/test";
import type { Card } from "../lib/api";
import { cardId, cardIs, freezeClock, nextCard, openFeed } from "./fixtures/feed";

test("QUE-06..09: A→B→C→B→C keeps the order; back sends nothing; revisits aren't skips; a like keeps C next", async ({
  page,
}) => {
  await freezeClock(page); // the revisit of B must be quick on any runner
  const feed = await openFeed(page);
  const a = feed.first;
  await page.keyboard.press("j");
  const b = await nextCard(page, a);
  await page.keyboard.press("j");
  const c = await nextCard(page, b);
  await expect.poll(() => feed.events.length).toBe(2);

  await page.keyboard.press("k"); // back to B
  await cardIs(page, b);
  const rec = feed.recommends.length;
  await page.keyboard.press("l"); // like B: re-ranks, but C must stay next
  await expect.poll(() => feed.events.map((e) => e.type)).toEqual(["view", "view", "like"]);
  await expect.poll(() => feed.recommends.length).toBeGreaterThan(rec);
  await page.keyboard.press("j");
  await cardIs(page, c);
  // Back from C sent nothing; flicking past the revisited B was not a skip of B.
  expect(feed.events.map((e) => [e.video_id, e.type])).toEqual([
    [a, "view"],
    [b, "view"],
    [b, "like"],
  ]);
});

test("QUE-10: going back several cards and re-ranking keeps the whole forward path", async ({
  page,
}) => {
  const feed = await openFeed(page);
  const path = [feed.first];
  for (let i = 0; i < 4; i++) {
    await page.keyboard.press("j");
    path.push(await nextCard(page, path.at(-1)!));
  }
  for (let i = 0; i < 3; i++) {
    await page.keyboard.press("k");
    await cardIs(page, path[path.length - 2 - i]);
  }
  const rec = feed.recommends.length;
  await page.keyboard.press("l"); // re-rank while three cards ahead are pinned
  await expect.poll(() => feed.recommends.length).toBeGreaterThan(rec);
  for (const id of path.slice(2)) {
    await page.keyboard.press("j");
    await cardIs(page, id);
  }
});

test("QUE-02: an older ranking that lands after a newer one is discarded", async ({ page }) => {
  let hold: "off" | "armed" | "held" = "off";
  let stale: number[] = [];
  await page.route(/\/recommend\?/, async (route) => {
    if (hold !== "armed") return route.continue();
    hold = "held";
    const res = await route.fetch();
    const list = ((await res.json()) as Card[]).reverse(); // different order: detectable if it wins
    stale = list.map((c) => c.video_id);
    await new Promise((r) => setTimeout(r, 1500));
    await route.fulfill({ response: res, json: list });
  });
  const feed = await openFeed(page);
  hold = "armed";
  await page.keyboard.press("l"); // ranking 1: held for 1.5 s, then delivered reversed
  await expect.poll(() => hold).toBe("held");
  await page.keyboard.press("l"); // unlike -> ranking 2, delivered at once
  await expect.poll(() => feed.rankings.length).toBe(3); // initial + ranking 2 + ranking 1
  const newer = feed.rankings[1].ids.filter((id) => id !== feed.first);
  const older = stale.filter((id) => id !== feed.first);
  test.skip(newer[0] === older[0], "both rankings start with the same card");
  await page.keyboard.press("j");
  await cardIs(page, newer[0]);
});

test("QUE-05: a swiped card that comes back in a ranking is not shown again", async ({ page }) => {
  let replay: Card | null = null;
  await page.route(/\/recommend\?/, async (route) => {
    const res = await route.fetch();
    const list = (await res.json()) as Card[];
    await route.fulfill({ response: res, json: replay ? [replay, ...list] : list });
  });
  const feed = await openFeed(page);
  replay = feed.cards.get(feed.first)!; // every later ranking puts A first again
  const seen = [feed.first];
  for (let i = 0; i < 4; i++) {
    await page.keyboard.press("j");
    seen.push(await nextCard(page, seen.at(-1)!));
  }
  expect(seen.filter((id) => id === feed.first)).toHaveLength(1);
});

test("QUE-14: slow /events with fast swipes: one event per card, no repeats", async ({ page }) => {
  await page.route(/\/events$/, async (route) => {
    await new Promise((r) => setTimeout(r, 600));
    await route.continue();
  });
  const feed = await openFeed(page);
  let id = feed.first;
  const seen = [id];
  for (let i = 0; i < 5; i++) {
    const ranked = feed.rankings.length;
    await page.keyboard.press("j");
    id = await nextCard(page, id);
    seen.push(id);
    // A swipe is ignored until the last one's event and re-rank are done.
    await expect.poll(() => feed.rankings.length).toBeGreaterThan(ranked);
  }
  await expect.poll(() => feed.events.length).toBe(5);
  expect(new Set(seen).size).toBe(6);
  expect(feed.events.map((e) => e.video_id)).toEqual(seen.slice(0, 5));
  expect(await cardId(page)).toBe(seen[5]);
});
