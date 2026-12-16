// Suites 14, 15, 17: the System dashboard, the Results page and page widths.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { API } from "./fixtures/feed";

type CI = { value: number; ci_low: number; ci_high: number };
const report = (name: string) =>
  JSON.parse(readFileSync(join(__dirname, "..", "..", "reports", `${name}.json`), "utf8"));
const num = (ci: CI, digits = 3, signed = false) =>
  [ci.value, ci.ci_low, ci.ci_high]
    .map((x) => (signed && x > 0 ? "+" : "") + x.toFixed(digits))
    .join("");
const rowText = async (page: Page, section: string, label: string) => {
  const s = page.locator(`section[aria-labelledby="${section}"]`);
  await s.scrollIntoViewIfNeeded(); // sections reveal as they scroll in
  return s.locator("tr", { hasText: label }).first().innerText();
};
const squash = (s: string) => s.replace(/[\s–]+/g, "");

const tick = (over: Record<string, unknown> = {}) => ({
  ts: 1,
  events_per_sec: 1,
  events_applied_per_sec: 1,
  events_total: 5,
  events_dropped: 0,
  recommend_latency_ms: { p50: 1, p95: 2, p99: 3 },
  recommend_requests: 4,
  model_version: 77,
  model_age_s: 1,
  model_swaps: 1,
  cache_hit_rate: null,
  ranker_mode: "tower_affinity",
  trainer: { loss: null, n_examples: 1, touched_items: 1 },
  uptime_s: 9,
  ...over,
});

test("DASH-01: the dashboard connects to the live stream", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/dashboard");
  await expect(page.getByTestId("stream-status")).toHaveText(/live/);
  await expect(page.locator("main")).not.toContainText(/NaN|undefined/);
  expect(errors).toEqual([]);
});

test("DASH-09, 10, ML-06: a malformed tick is skipped and a loss of null renders", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route(/\/metrics\/stream$/, (r) =>
    r.fulfill({
      headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
      body: `data: {"broken": NaN\n\ndata: ${JSON.stringify(tick())}\n\n`,
    }),
  );
  await page.goto("/dashboard");
  await expect(page.locator("main")).toContainText("77"); // the valid tick after the bad one
  await expect(page.locator("main")).toContainText(/loss\s*null/);
  await expect(page.locator("main")).not.toContainText(/NaN|undefined/);
  expect(errors).toEqual([]);
});

test("RES-01: Results needs no API", async ({ page }) => {
  await page.route(API, (r) => r.abort());
  await page.goto("/results");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByText("recall@300")).toBeVisible();
});

test("RES-02, 03: retrieval and ranking tables match reports/*.json", async ({ page }) => {
  const retrieval = report("retrieval");
  const ranking = report("ranking");
  await page.goto("/results");
  const m = retrieval.metrics;
  for (const [label, key] of [
    ["Two-tower + FAISS", "two_tower"],
    ["Popularity", "popularity"],
  ]) {
    const row = squash(await rowText(page, "retrieval", label));
    expect(row).toContain(num(m["recall@50"][key]));
    expect(row).toContain(num(m["recall@300"][key]));
  }
  for (const [name, x] of Object.entries<Record<string, CI>>(ranking.models)) {
    const row = squash(await rowText(page, "ranking", name.replaceAll("_", " ")));
    for (const k of ["gauc_click", "ndcg@10", "auc_click", "auc_long_view"]) {
      if (x[k]) expect(row, `${name} ${k}`).toContain(num(x[k]));
    }
  }
});

test("RES-04, 05, 06: paired differences and verdicts match freshness.json", async ({ page }) => {
  const f = report("freshness");
  await page.goto("/results");
  const verdict = (d: CI) => (d.ci_low > 0 ? "better" : d.ci_high < 0 ? "worse" : "no difference");
  const rows = page.locator("tr", { hasText: "vs" });
  await expect(rows).toHaveCount(Object.keys(f.paired_deltas_test).length);
  const texts = (await rows.allInnerTexts()).map(squash);
  for (const d of Object.values<Record<string, CI>>(f.paired_deltas_test)) {
    const hit = texts.find((t) => t.includes(num(d.gauc_click, 4, true)));
    expect(hit, `paired GAUC ${d.gauc_click.value}`).toBeTruthy();
    expect(hit).toContain(num(d["ndcg@10"], 4, true));
    expect(hit!.endsWith(squash(verdict(d.gauc_click)))).toBe(true);
  }
  // The headline negative result, and the live-state positive one, as the current reports say.
  const online = f.paired_deltas_test["C_online_sparse_60min - B_daily_retrain"].gauc_click;
  const live = f.paired_deltas_test["A_static - A0_static_frozen_state"].gauc_click;
  expect(verdict(online)).toBe("worse");
  expect(verdict(live)).toBe("better");
});

test("RES-11: the serving section matches loadtest.json", async ({ page }) => {
  const l = report("loadtest");
  await page.goto("/results");
  const section = page.locator('section[aria-labelledby="latency"]');
  await section.scrollIntoViewIfNeeded(); // it reveals as it scrolls in
  await expect(section).toContainText(`${l.recommend_ms.p95}`);
  await expect(section).toContainText(`${l.recommend_rps}`);
  await expect(section).toContainText(
    `/recommend p50 / p95 / p99: ${l.recommend_ms.p50} / ${l.recommend_ms.p95} / ${l.recommend_ms.p99} ms`,
  );
  await expect(section).toContainText(`${l.errors} errors`);
});

test("UI-05, DASH-22: no page scrolls sideways at 320 px", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  for (const path of ["/", "/dashboard", "/results"]) {
    await page.goto(path);
    await expect(page.locator("main")).toBeVisible();
    if (path === "/") await expect(page.getByTestId("video-card")).toHaveCount(1);
    const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(over, path).toBeLessThanOrEqual(0);
  }
});
