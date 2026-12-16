// Bundle ../reports/*.json (written by the backend scripts) into one file the /results page
// imports at build time, and copy the freshness plot. Missing reports become null.
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const SRC = new URL("../../reports/", import.meta.url);
const OUT = new URL("../lib/reports.json", import.meta.url);
if (!existsSync(SRC) && existsSync(OUT)) {
  // e.g. a `vercel deploy` upload of frontend/ only: keep the bundle synced before upload
  console.log("no ../reports; keeping existing lib/reports.json");
  process.exit(0);
}
const NAMES = ["retrieval", "ranking", "freshness", "loadtest"];

const bundle = Object.fromEntries(
  NAMES.map((n) => {
    const f = new URL(`${n}.json`, SRC);
    return [n, existsSync(f) ? JSON.parse(readFileSync(f, "utf8")) : null];
  }),
);
writeFileSync(OUT, JSON.stringify(bundle));
const png = new URL("freshness.png", SRC);
if (existsSync(png)) {
  mkdirSync(new URL("../public/", import.meta.url), { recursive: true });
  copyFileSync(png, new URL("../public/freshness.png", import.meta.url));
}
console.log(`synced reports: ${NAMES.filter((n) => bundle[n]).join(", ")}`);
