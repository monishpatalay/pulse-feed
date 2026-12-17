// Suites 05, 06, 09: watch-time events, like/unlike, and the Why? sheet (real API).
import { expect, test } from "@playwright/test";
import { nameTags } from "../lib/api";
import { cardId, freezeClock, likeButton, nextCard, openFeed } from "./fixtures/feed";

const SKIP_BELOW_MS = 1500;
const markFor = (durationS: number) => Math.max(1500, Math.min(5000, 0.7 * durationS * 1000));

test("EVT-01, 07: a quick swipe sends one skip-length view with the right session, video and time", async ({
  page,
}) => {
  await freezeClock(page); // "quick" must not depend on the runner's speed
  const feed = await openFeed(page);
  const sid = feed.recommends[0].searchParams.get("session_id");
  const pageNow = () => page.evaluate(() => Date.now());
  const before = await pageNow();
  await page.keyboard.press("j");
  await nextCard(page, feed.first);
  await expect.poll(() => feed.events.length).toBe(1);
  const [e] = feed.events;
  expect(e).toMatchObject({ session_id: sid, video_id: feed.first, type: "view" });
  expect(e.watch_ms).toBeLessThan(SKIP_BELOW_MS);
  expect(e.ts).toBeGreaterThanOrEqual(before);
  expect(e.ts).toBeLessThanOrEqual(await pageNow());
});

test("EVT-02: watching past the skip mark but short of a long view sends an ordinary view", async ({
  page,
}) => {
  const feed = await openFeed(page);
  const mark = markFor(feed.cards.get(feed.first)!.card.duration_s);
  test.skip(mark < 2500, "this card's long-view mark is too close to the skip mark");
  await page.waitForTimeout(SKIP_BELOW_MS + 300); // dwell time is the input under test
  await page.keyboard.press("j");
  await expect.poll(() => feed.events.length).toBe(1);
  expect(feed.events[0].watch_ms).toBeGreaterThanOrEqual(SKIP_BELOW_MS);
  expect(feed.events[0].watch_ms).toBeLessThan(mark);
  await expect(page.getByTestId("event-log")).toContainText("view");
});

test("EVT-03, 04, 06, REC-03: the long view is sent once at the mark, re-ranks, and is not re-sent", async ({
  page,
}) => {
  const feed = await openFeed(page);
  const mark = markFor(feed.cards.get(feed.first)!.card.duration_s);
  const rec0 = feed.recommends.length;
  const long = await page.waitForRequest((r) => r.url().endsWith("/events"), {
    timeout: mark + 5000,
  });
  expect(long.postDataJSON().events[0]).toMatchObject({
    video_id: feed.first,
    type: "view",
    watch_ms: Math.round(mark),
  });
  await expect.poll(() => feed.recommends.length).toBeGreaterThan(rec0); // tail re-ranked
  // Staying on the card does not repeat it: wait out a second mark, then swipe.
  await page.waitForTimeout(mark);
  await page.keyboard.press("j");
  const b = await nextCard(page, feed.first);
  await page.keyboard.press("j"); // positive control: the next swipe is reported
  await nextCard(page, b);
  await expect.poll(() => feed.events.length).toBe(2);
  expect(feed.events.filter((e) => e.video_id === feed.first)).toHaveLength(1);
});

test("EVT-05: leaving a card before its mark cancels its long-view timer", async ({ page }) => {
  const feed = await openFeed(page);
  const mark = markFor(feed.cards.get(feed.first)!.card.duration_s);
  await page.keyboard.press("j");
  const b = await nextCard(page, feed.first);
  const left = Date.now();
  // Positive control: the card we stay on gets its own long view.
  await page.waitForRequest(
    (r) => r.url().endsWith("/events") && r.postDataJSON().events[0].video_id === b,
    { timeout: 10_000 },
  );
  await page.waitForTimeout(Math.max(0, mark + 300 - (Date.now() - left)));
  expect(feed.events.filter((e) => e.video_id === feed.first)).toHaveLength(1);
});

test("LIKE-01, 02, 05, SIG-06: heart and L like and unlike; each sends one event; the log follows", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await likeButton(page).click();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("event-log").getByText("like", { exact: true })).toHaveCount(1);
  await likeButton(page).click();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("event-log").getByText("like", { exact: true })).toHaveCount(0);
  await page.keyboard.press("l");
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => feed.events.map((e) => e.type)).toEqual(["like", "unlike", "like"]);
  expect(feed.events.every((e) => e.video_id === feed.first)).toBe(true);
});

test("LIKE-06: holding L likes once; the key's auto-repeat is ignored", async ({ page }) => {
  const feed = await openFeed(page);
  for (let i = 0; i < 10; i++) await page.keyboard.down("l"); // downs after the first are repeats
  await page.keyboard.up("l");
  await page.keyboard.press("l"); // positive control: a fresh press still toggles
  await page.keyboard.press("j"); // sentinel: sent after everything above
  await nextCard(page, feed.first);
  await expect.poll(() => feed.events.length).toBeGreaterThanOrEqual(3);
  expect(feed.events.map((e) => e.type)).toEqual(["like", "unlike", "view"]);
});

// A 1280x720 laptop: the phone fills the height, so a taller signal panel moves the page.
test.describe(() => {
  test.use({ viewport: { width: 1280, height: 720 } });

  test("LIKE-07: rapid L presses keep the page still; fading log rows take no space", async ({
    page,
  }) => {
    const feed = await openFeed(page);
    // 45 presses (a 1.5 s burst) fire inside the page 33 ms apart, so CI round trips can't
    // space them out; every frame meanwhile records how far the phone has moved.
    const shift = await page.evaluate(async () => {
      const card = document.querySelector('[data-testid="video-card"]')!;
      const y0 = card.getBoundingClientRect().y;
      let max = 0;
      const sample = async (ms: number) => {
        for (const t0 = performance.now(); performance.now() - t0 < ms;) {
          await new Promise(requestAnimationFrame);
          max = Math.max(max, Math.abs(card.getBoundingClientRect().y - y0));
        }
      };
      for (let i = 0; i < 45; i++) {
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "l" }));
        await sample(33);
      }
      await sample(600);
      return max;
    });
    // Positive control: the burst happened. Only likes count: a slow runner can pass the card's
    // long-view mark meanwhile and send a view too.
    const likes = () => feed.events.filter((e) => e.type === "like" || e.type === "unlike");
    await expect.poll(() => likes().length).toBe(45);
    await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
    expect(shift).toBeLessThan(1);
  });
});

test("LIKE-03, 04: double-click likes; double-clicking a liked card keeps it liked, no new event", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await page.getByTestId("video-card").dblclick();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("video-card").dblclick();
  await page.keyboard.press("j"); // positive control: a later event does arrive
  await nextCard(page, feed.first);
  await expect.poll(() => feed.events.length).toBe(2);
  expect(feed.events.map((e) => e.type)).toEqual(["like", "view"]);
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "false"); // new card
});

test("REC-02, QUE-01: a like re-ranks the tail but keeps the card on screen", async ({ page }) => {
  const feed = await openFeed(page);
  const rec0 = feed.recommends.length;
  await page.keyboard.press("l");
  await expect.poll(() => feed.recommends.length).toBeGreaterThan(rec0);
  expect(await cardId(page)).toBe(feed.first);
});

test("REC-10, 11: every browser ranking request passes mark_seen=false", async ({ page }) => {
  const feed = await openFeed(page);
  await page.keyboard.press("l");
  await page.keyboard.press("j");
  await nextCard(page, feed.first);
  await expect.poll(() => feed.recommends.length).toBeGreaterThanOrEqual(3);
  expect(feed.recommends.map((u) => u.searchParams.get("mark_seen"))).toEqual(
    feed.recommends.map(() => "false"),
  );
});

test("WHY-01..03, 10, 14: Why? opens by click and W, shows this card's reason, closes on W/Esc", async ({
  page,
}) => {
  const feed = await openFeed(page);
  const why = page.getByTestId("why");
  await page.getByRole("button", { name: "Why?" }).click();
  await expect(why).toContainText(nameTags(feed.cards.get(feed.first)!.reason));
  await expect(why).toContainText(feed.cards.get(feed.first)!.score.toFixed(3));
  await expect(why).not.toContainText(/#\d+\b/);
  await page.keyboard.press("w");
  await expect(why).toHaveCount(0);
  await page.keyboard.press("w");
  await expect(why).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(why).toHaveCount(0);

  await page.keyboard.press("j");
  const b = await nextCard(page, feed.first);
  await page.keyboard.press("w");
  await expect(why).toContainText(nameTags(feed.cards.get(b)!.reason));
});

test("WHY-07, 08, 09: a tap on the sheet, the video or outside the phone closes Why?", async ({
  page,
}) => {
  await openFeed(page);
  const why = page.getByTestId("why");
  const open = async () => {
    await page.keyboard.press("w");
    await expect(why).toBeVisible();
  };
  await open();
  await why.click();
  await expect(why).toHaveCount(0);
  await page.waitForTimeout(450); // the reopen guard (WHY_REOPEN_GUARD_MS) is part of the design
  await open();
  await page.getByTestId("why-backdrop").click({ position: { x: 50, y: 50 } });
  await expect(why).toHaveCount(0);
  await page.waitForTimeout(450);
  await open();
  await page.mouse.click(200, 450); // left of the phone frame
  await expect(why).toHaveCount(0);
});
