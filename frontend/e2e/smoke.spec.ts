import { expect, test } from "@playwright/test";

const card = (id: number, tag: number) => ({
  video_id: id,
  score: 0.5,
  p_click: 0.3,
  reason: `similar to 1 video you watched fully (#${tag})`,
  card: { tags: [tag], primary_tag: tag, duration_s: 12, views: 1200, ctr: 0.4 },
});

test("feed: loads a card, swipes, logs the event, explains itself; results page renders", async ({
  page,
}) => {
  const posted: unknown[] = [];
  let next = 0;
  await page.route("**/personas", (r) =>
    r.fulfill({ json: [{ user_id: 7, label: "Persona 7", top_tags: [3], n_pos: 10 }] }),
  );
  await page.route("**/session", (r) => r.fulfill({ json: { session_id: "s1" } }));
  await page.route("**/recommend?**", (r) =>
    r.fulfill({ json: Array.from({ length: 10 }, (_, i) => card(next++ * 10 + i, 5)) }),
  );
  await page.route("**/events", async (r) => {
    posted.push(r.request().postDataJSON());
    await r.fulfill({ status: 202, json: { accepted: 1 } });
  });
  await page.route("**/metrics", (r) => r.fulfill({ json: { model_version: 3 } }));

  await page.goto("/");
  await expect(page.getByTestId("video-card")).toBeVisible();
  await expect(page.getByLabel("Live signals")).toContainText("v3");

  await page.getByTestId("next").click();
  await expect.poll(() => posted.length).toBe(1);
  expect(posted[0]).toMatchObject({ events: [{ session_id: "s1", type: "view" }] });
  await expect(page.getByTestId("event-log").locator("li")).toHaveCount(1);

  await page.keyboard.press("w");
  await expect(page.getByTestId("why")).toContainText("watched fully");

  await page.goto("/results");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByText("Recall@300")).toBeVisible();
});
