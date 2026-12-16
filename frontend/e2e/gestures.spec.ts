// Suite 04 (desktop): keys, buttons, wheel and trackpad, and the page scroll lock.
import { expect, test, type Page } from "@playwright/test";
import { cardId, cardIs, hoverCard, nextCard, openFeed, trackpadFlick } from "./fixtures/feed";

const scrolled = (page: Page) =>
  page.evaluate(() => [window.scrollY, document.scrollingElement!.scrollTop]);

test("NAV-01, 02: Next, j, ArrowDown and Space each move exactly one card", async ({ page }) => {
  const feed = await openFeed(page);
  let id = feed.first;
  const seen = [id];
  for (const go of [
    () => page.getByTestId("next").click(),
    () => page.keyboard.press("j"),
    () => page.keyboard.press("ArrowDown"),
    () => page.keyboard.press(" "),
  ]) {
    await go();
    id = await nextCard(page, id);
    seen.push(id);
    await expect.poll(() => feed.events.length).toBe(seen.length - 1); // one view per move
  }
  expect(new Set(seen).size).toBe(seen.length);
  expect(feed.events.map((e) => e.video_id)).toEqual(seen.slice(0, -1));
});

test("NAV-03, 04: ArrowUp/k go back; back on the first card does nothing and sends nothing", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await page.keyboard.press("k");
  await page.keyboard.press("ArrowUp");
  await page.keyboard.press("j"); // positive control: input is live, and it moves on
  const b = await nextCard(page, feed.first);
  expect(feed.events.map((e) => e.video_id)).toEqual([feed.first]);
  await page.keyboard.press("ArrowUp");
  await cardIs(page, feed.first);
  await page.keyboard.press("j");
  await cardIs(page, b);
  await page.keyboard.press("k");
  await cardIs(page, feed.first);
});

test("WHL-01, 02, 06, 11: one notch or one trackpad flick = one card; reverse goes back; page never scrolls", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await hoverCard(page);
  const lock = await page.evaluate(() => [
    getComputedStyle(document.documentElement).overflow,
    getComputedStyle(document.body).overscrollBehaviorY,
  ]);
  expect(lock).toEqual(["hidden", "none"]);

  await trackpadFlick(page, 1);
  const b = await nextCard(page, feed.first);
  await trackpadFlick(page, -1); // exactly one card back means the flick moved exactly one
  await cardIs(page, feed.first);
  await page.mouse.wheel(0, 120);
  await cardIs(page, b);
  expect(await scrolled(page)).toEqual([0, 0]);
});

test("WHL-03: twelve quick flicks, each starting inside the last one's momentum, move twelve cards", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await hoverCard(page);
  for (let f = 0; f < 12; f++) {
    for (let i = 0; i < 12; i++) {
      await page.mouse.wheel(0, i < 3 ? 30 * (i + 1) : 90 * Math.exp(-(i - 3) / 4));
      await page.waitForTimeout(30); // input pacing
    }
  }
  await expect.poll(() => feed.events.length).toBe(12);
  expect(new Set(feed.events.map((e) => e.video_id)).size).toBe(12);
});

test("WHL-05: a mouse wheel spun steadily keeps moving cards and never freezes", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await hoverCard(page);
  for (let i = 0; i < 20; i++) {
    await page.mouse.wheel(0, 100);
    await page.waitForTimeout(120); // one notch every 120 ms
  }
  await expect.poll(() => feed.events.length).toBeGreaterThanOrEqual(5);
  const moved = feed.events.length;
  const at = await cardId(page);
  await page.waitForTimeout(400); // a quiet gap, then one more notch must still work
  await page.mouse.wheel(0, 100);
  await nextCard(page, at);
  await expect.poll(() => feed.events.length).toBe(moved + 1);
});

test("UI-03, 04: the feed locks page scroll; Results scrolls again after leaving it", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 664 });
  await openFeed(page);
  await page
    .getByRole("link", { name: /Results/ })
    .first()
    .click();
  await expect(page).toHaveURL(/results/);
  await expect(page.locator("html")).not.toHaveClass(/feed-lock/);
  await page.mouse.move(200, 400);
  await page.mouse.wheel(0, 800);
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(0);
});

test("WHL-04: sixty flicks through a large (mocked) feed never stall, repeat or empty it", async ({
  page,
}) => {
  test.setTimeout(120_000); // 60 flicks of real input timing take ~50 s
  let n = 0;
  const posted: number[] = [];
  await page.route(/\/personas$/, (r) => r.fulfill({ json: [] }));
  await page.route(/\/session$/, (r) => r.fulfill({ json: { session_id: "big" } }));
  await page.route(/\/metrics$/, (r) => r.fulfill({ json: { model_version: 1 } }));
  await page.route(/\/recommend\?/, (r) =>
    r.fulfill({
      json: Array.from({ length: 10 }, () => {
        const id = n++;
        return {
          video_id: id,
          score: 0.5,
          p_click: 0.3,
          reason: "exploring something new for you",
          card: { tags: [id % 30], primary_tag: id % 30, duration_s: 30, views: 9, ctr: 0.1 },
        };
      }),
    }),
  );
  await page.route(/\/events$/, (r) => {
    posted.push(
      ...r
        .request()
        .postDataJSON()
        .events.map((e: { video_id: number }) => e.video_id),
    );
    return r.fulfill({ status: 202, json: { accepted: 1 } });
  });
  await page.goto("/");
  await cardId(page);
  await hoverCard(page);
  for (let f = 0; f < 60; f++) {
    for (let i = 0; i < 12; i++) {
      await page.mouse.wheel(0, i < 3 ? 30 * (i + 1) : 90 * Math.exp(-(i - 3) / 4));
      await page.waitForTimeout(30); // input pacing
    }
  }
  await expect.poll(() => posted.length).toBeGreaterThanOrEqual(55);
  expect(new Set(posted).size).toBe(posted.length); // no card shown twice
  await expect(page.getByTestId("video-card")).toHaveCount(1); // not stuck on an empty queue
  const at = await cardId(page);
  await page.keyboard.press("j");
  await nextCard(page, at);
});
