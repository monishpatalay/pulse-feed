// Suites 12 and 16: API failures, throttling, hung requests and expired sessions (real API;
// page.route breaks single requests).
import { expect, test } from "@playwright/test";
import { API, cardId, nextCard, openFeed } from "./fixtures/feed";

const offline = /swipes aren't reaching the server/;

test("ERR-01: API down at load shows a clear message", async ({ page }) => {
  await page.route(API, (r) => r.abort());
  await page.goto("/");
  await expect(page.getByText(/Can't reach the API/)).toBeVisible();
  await expect(page.getByTestId("video-card")).toHaveCount(0);
});

test("ERR-02, 03: /session or the first ranking failing shows an error, never a card", async ({
  page,
}) => {
  await page.route(/\/session$/, (r) => r.fulfill({ status: 500, body: "boom" }));
  await page.goto("/");
  await expect(page.getByText(/Can't reach the API.*session -> 500/)).toBeVisible();
  await page.unroute(/\/session$/);
  await page.route(/\/recommend\?/, (r) => r.fulfill({ status: 500, body: "boom" }));
  await page.reload();
  await expect(page.getByText(/Can't reach the API.*recommend.* -> 500/)).toBeVisible();
  await expect(page.getByTestId("video-card")).toHaveCount(0);
});

test("ERR-05, 06, 08: failed events/re-ranks show the offline notice, keep the feed usable, and recover", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await page.route(/\/(events|recommend\?)/, (r) => r.abort());
  await page.keyboard.press("j");
  const b = await nextCard(page, feed.first);
  await expect(page.getByRole("status")).toHaveText(offline);
  await page.keyboard.press("j"); // the queued cards still work while offline
  const c = await nextCard(page, b);
  await page.unroute(/\/(events|recommend\?)/);
  await page.keyboard.press("j");
  await nextCard(page, c);
  await expect(page.getByRole("status")).toHaveCount(0);
});

test("RATE-08: a 429 before the first card shows the rate-limit message", async ({ page }) => {
  await page.route(/\/session$/, (r) =>
    r.fulfill({ status: 429, headers: { "Retry-After": "30" }, body: "slow down" }),
  );
  await page.goto("/");
  await expect(page.getByText(/Too many requests from your network/)).toBeVisible();
});

test("RATE-09: a 429 mid-session shows the slow-down banner, not the offline one", async ({
  page,
}) => {
  const feed = await openFeed(page);
  await page.route(/\/events$/, (r) =>
    r.fulfill({ status: 429, headers: { "Retry-After": "30" }, body: "slow down" }),
  );
  await page.keyboard.press("j");
  await nextCard(page, feed.first);
  await expect(page.getByRole("status")).toHaveText(/rate-limiting you/);
});

test("ERR-16: the photo service being down leaves a working feed without photos or credits", async ({
  page,
}) => {
  await page.route(/openverse/, (r) => r.abort());
  const feed = await openFeed(page);
  const card = page.getByTestId("video-card");
  await expect(card.locator("img")).toHaveCount(0);
  await expect(card.getByRole("link")).toHaveCount(0);
  await page.keyboard.press("j");
  await nextCard(page, feed.first);
});

test("ERR-11, QUE-13 (BUG-03): an empty first ranking is retried instead of loading forever", async ({
  page,
}) => {
  let empties = 1;
  await page.route(/\/recommend\?/, (r) =>
    empties-- > 0 ? r.fulfill({ json: [] }) : r.continue(),
  );
  await page.goto("/");
  await expect(page.getByText(/Tuning your feed/)).toBeVisible();
  await cardId(page); // a card arrives without a reload
});

test("ERR-13 (BUG-05): a request that never answers times out and unblocks the feed", async ({
  page,
}) => {
  test.setTimeout(45_000);
  const feed = await openFeed(page);
  await page.route(/\/recommend\?/, () => {}); // never answered
  await page.keyboard.press("j"); // moves; its re-rank hangs
  const b = await nextCard(page, feed.first);
  await expect(page.getByRole("status")).toHaveText(offline, { timeout: 20_000 });
  await page.unroute(/\/recommend\?/);
  await page.keyboard.press("j");
  await nextCard(page, b);
});

test("ERR-14, STA-05 (BUG-06): an expired session is replaced and the feed carries on", async ({
  page,
}) => {
  const sessions: string[] = [];
  page.on("response", async (r) => {
    if (r.url().endsWith("/session") && r.ok()) sessions.push((await r.json()).session_id);
  });
  const feed = await openFeed(page);
  const old = feed.recommends[0].searchParams.get("session_id")!;
  // From now on the server has forgotten the old session (as after 2 h idle).
  await page.route(API, (r) => {
    const req = r.request();
    const usesOld =
      req.url().includes(`session_id=${old}`) || (req.postData() ?? "").includes(old);
    return usesOld ? r.fulfill({ status: 404, json: { detail: "unknown session" } }) : r.continue();
  });
  await page.keyboard.press("j");
  const b = await nextCard(page, feed.first);
  await expect.poll(() => sessions.length).toBe(2);
  const fresh = sessions[1];
  await expect.poll(() => feed.events.some((e) => e.session_id === fresh)).toBe(true);
  await page.keyboard.press("j");
  await nextCard(page, b);
  await expect.poll(() => feed.events.filter((e) => e.session_id === fresh).length).toBe(2);
  await expect(page.getByRole("status")).toHaveCount(0);
});
