// Suite 04 (touch) and WHY-11/12 on an iPhone-sized Chromium, with real CDP touch events.
import { expect, test, type CDPSession, type Page } from "@playwright/test";
import { cardIs, freezeClock, likeButton, nextCard, openFeed, pass } from "./fixtures/feed";

async function swipe(page: Page, cdp: CDPSession, fromY: number, toY: number, x = 180) {
  const steps = 8;
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [{ x, y: fromY }],
  });
  for (let i = 1; i <= steps; i++) {
    const y = fromY + ((toY - fromY) * i) / steps;
    await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x, y }] });
    await pass(page, 16); // one frame per move: input pacing
  }
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
}

const scrollY = (page: Page) => page.evaluate(() => window.scrollY);

test("TCH-01, 02, 06, 07: swipe up = next, down = back, first card stays; the page never scrolls", async ({
  page,
}) => {
  await freezeClock(page); // the revisit of the first card must be quick on any runner
  const feed = await openFeed(page);
  const cdp = await page.context().newCDPSession(page);
  const h = page.viewportSize()!.height;
  const docH = await page.evaluate(() => document.scrollingElement!.scrollHeight - innerHeight);
  expect(docH).toBeLessThanOrEqual(0);

  await swipe(page, cdp, h * 0.4, h * 0.4 + 200); // down on the first card
  await swipe(page, cdp, h * 0.7, h * 0.2); // positive control: up moves on
  const b = await nextCard(page, feed.first);
  await swipe(page, cdp, h * 0.3, h * 0.8);
  await cardIs(page, feed.first);
  await swipe(page, cdp, h * 0.7, h * 0.2);
  await cardIs(page, b);
  expect(await scrollY(page)).toBe(0);
  // Down-swipe on the first card sent nothing; the up-swipe sent one view of it.
  expect(feed.events.map((e) => e.video_id)).toEqual([feed.first]);
});

test("TCH-03: a slow drag past 70 px moves on", async ({ page }) => {
  const feed = await openFeed(page);
  const cdp = await page.context().newCDPSession(page);
  const h = page.viewportSize()!.height;
  const x = 180;
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [{ x, y: h * 0.6 }],
  });
  for (let i = 1; i <= 20; i++) {
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchMove",
      touchPoints: [{ x, y: h * 0.6 - i * 6 }],
    });
    await page.waitForTimeout(40); // slow: ~150 px/s
  }
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await nextCard(page, feed.first);
});

test("LIKE-03, 04, 05 (touch): heart tap toggles; double-tap likes and keeps a like", async ({
  page,
}) => {
  const feed = await openFeed(page);
  const vp = page.viewportSize()!;
  await likeButton(page).tap();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await likeButton(page).tap();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "false");
  const doubleTap = async () => {
    await page.touchscreen.tap(vp.width / 2, vp.height / 2);
    await page.waitForTimeout(80); // the gap between the two taps of a double-tap
    await page.touchscreen.tap(vp.width / 2, vp.height / 2);
  };
  await doubleTap();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await doubleTap();
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => feed.events.map((e) => e.type)).toEqual(["like", "unlike", "like"]);
});

test("WHY-11, 12: a swipe with Why? open only closes it; a tap over the Why? button doesn't reopen it", async ({
  page,
}) => {
  const feed = await openFeed(page);
  const cdp = await page.context().newCDPSession(page);
  const h = page.viewportSize()!.height;
  const why = page.getByTestId("why");
  const whyButton = page.getByRole("button", { name: "Why?" });

  await whyButton.tap();
  await expect(why).toBeVisible();
  await swipe(page, cdp, h * 0.7, h * 0.2);
  await expect(why).toHaveCount(0);
  await cardIs(page, feed.first); // closed, not skipped

  await page.waitForTimeout(450); // past the reopen guard
  await whyButton.tap();
  await expect(why).toBeVisible();
  const box = (await whyButton.boundingBox())!;
  await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2); // lands on the sheet
  await expect(why).toHaveCount(0);
  await page.waitForTimeout(450); // the guard window has passed and it is still closed
  await expect(why).toHaveCount(0);
  expect(await scrollY(page)).toBe(0);
});
