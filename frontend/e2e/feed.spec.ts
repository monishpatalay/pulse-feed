// Suites 01-02: startup, navigation, personas and session isolation (real API, fixture model).
import { expect, test } from "@playwright/test";
import { API, API_URL, cardId, likeButton, nextCard, openFeed } from "./fixtures/feed";

test("APP-01..04: first card loads from a new anonymous session, k=10, mark_seen=false", async ({
  page,
}) => {
  const calls: string[] = [];
  const sessionBodies: unknown[] = [];
  page.on("request", (r) => {
    if (!API.test(r.url())) return;
    calls.push(new URL(r.url()).pathname);
    if (r.url().endsWith("/session")) sessionBodies.push(r.postDataJSON());
  });
  const feed = await openFeed(page);
  expect(calls).toEqual(
    expect.arrayContaining(["/personas", "/session", "/recommend", "/metrics"]),
  );
  expect(sessionBodies).toEqual([{ persona_user_id: null }]);
  const first = feed.recommends[0];
  expect(first.searchParams.get("k")).toBe("10");
  expect(first.searchParams.get("mark_seen")).toBe("false");
  expect(feed.errors).toEqual([]);
});

test("APP: nav links reach every page and mark the current one", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: /System/ }).click();
  await expect(page).toHaveURL(/dashboard/);
  await page.getByRole("link", { name: /Results/ }).click();
  await expect(page).toHaveURL(/results/);
  await page.getByRole("link", { name: /Feed/ }).first().click();
  await expect(page.getByRole("link", { name: "01 Feed" })).toHaveAttribute("aria-current", "page");
});

test("PER-01, 02, 04: picker lists /personas; choosing one (and back) starts the right session", async ({
  page,
}) => {
  const personas = await (await page.request.get(`${API_URL}/personas`)).json();
  const sessions: unknown[] = [];
  page.on("request", (r) => r.url().endsWith("/session") && sessions.push(r.postDataJSON()));
  const feed = await openFeed(page);
  const options = page.getByTestId("persona").locator("option");
  await expect(options).toHaveCount(personas.length + 1);
  await expect(page.getByTestId("persona")).not.toContainText(/#\d+\b/);

  const sid0 = feed.recommends[0].searchParams.get("session_id");
  await page.getByTestId("persona").selectOption(String(personas[0].user_id));
  await expect.poll(() => sessions.length).toBe(2);
  expect(sessions[1]).toEqual({ persona_user_id: personas[0].user_id });
  await expect.poll(() => feed.recommends.at(-1)!.searchParams.get("session_id")).not.toBe(sid0);

  await page.getByTestId("persona").selectOption("");
  await expect.poll(() => sessions.length).toBe(3);
  expect(sessions[2]).toEqual({ persona_user_id: null });
});

test("PER-03: switching persona resets likes, the log and swipe-back history", async ({ page }) => {
  const personas = await (await page.request.get(`${API_URL}/personas`)).json();
  const feed = await openFeed(page);
  await page.keyboard.press("l");
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("j");
  await nextCard(page, feed.first);
  await expect(page.getByTestId("event-log").locator("li")).not.toHaveCount(0);

  await page.getByTestId("persona").selectOption(String(personas[0].user_id));
  await expect(page.getByTestId("event-log")).toContainText(/Swipe to begin/);
  await expect(likeButton(page)).toHaveAttribute("aria-pressed", "false");
  const fresh = await cardId(page);
  await page.keyboard.press("ArrowUp"); // nothing behind the first card of the new session
  await expect(page.getByTestId("event-log")).toContainText(/Swipe to begin/);
  expect(await cardId(page)).toBe(fresh);
});

test("PER-05: two browser contexts get separate sessions and separate events", async ({
  browser,
}) => {
  const [a, b] = await Promise.all([browser.newPage(), browser.newPage()]);
  const fa = await openFeed(a);
  const fb = await openFeed(b);
  const sa = fa.recommends[0].searchParams.get("session_id");
  const sb = fb.recommends[0].searchParams.get("session_id");
  expect(sa).not.toBe(sb);
  await a.keyboard.press("j");
  await expect.poll(() => fa.events.length).toBe(1);
  expect(fa.events[0].session_id).toBe(sa);
  expect(fb.events).toEqual([]);
  await Promise.all([a.close(), b.close()]);
});

test("PER-06, 07, QUE-15: a slow re-rank from the old session never reaches the new feed", async ({
  page,
}) => {
  const personas = await (await page.request.get(`${API_URL}/personas`)).json();
  let slowSid: string | null = null;
  await page.route(/\/recommend\?/, async (route) => {
    const sid = new URL(route.request().url()).searchParams.get("session_id");
    if (sid === slowSid) await new Promise((r) => setTimeout(r, 2500));
    await route.continue().catch(() => {}); // the page may have moved on; that is the point
  });
  const feed = await openFeed(page);
  slowSid = feed.recommends[0].searchParams.get("session_id");
  await page.keyboard.press("l"); // like -> re-rank of the OLD session, held for 2.5 s
  await page.getByTestId("persona").selectOption(String(personas[0].user_id));
  await expect.poll(() => feed.rankings.some((r) => r.sid !== slowSid)).toBe(true);
  // Let the held old-session response land, then walk the new feed.
  await expect.poll(() => feed.rankings.filter((r) => r.sid === slowSid).length).toBe(2);
  const newIds = () =>
    new Set(feed.rankings.filter((r) => r.sid !== slowSid).flatMap((r) => r.ids));
  let id = await cardId(page);
  for (let i = 0; i < 4; i++) {
    expect(newIds().has(id), `card ${id} came from the old session`).toBe(true);
    await page.keyboard.press("j");
    id = await nextCard(page, id);
  }
});
