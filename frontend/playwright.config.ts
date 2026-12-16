import { defineConfig, devices } from "@playwright/test";

// Production build against a real API trained on the fixture (scripts/e2e-api.sh, port 8100).
// smoke.spec.ts mocks the API in the test itself; the others hit the real one and use
// page.route only to delay or fail single requests.
const API_PORT = 8100;

export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  workers: process.env.CI ? 2 : 3,
  retries: 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: "http://localhost:3100", trace: "retain-on-failure" },
  projects: [
    {
      name: "desktop",
      testIgnore: /(mobile|gestures)\.spec/,
      use: { viewport: { width: 1440, height: 900 } },
    },
    // Wheel gestures are told apart by event timing; under parallel CPU load the injected events
    // bunch up and one flick reads as several. So they run alone, after everything else.
    {
      name: "gestures",
      testMatch: /gestures\.spec/,
      dependencies: ["desktop", "mobile"],
      workers: 1,
      use: { viewport: { width: 1440, height: 900 } },
    },
    // iPhone viewport and touch, in Chromium (CDP touch events drive real swipes).
    {
      name: "mobile",
      testMatch: /mobile\.spec/,
      use: { ...devices["iPhone 13"], browserName: "chromium", defaultBrowserType: "chromium" },
    },
  ],
  webServer: [
    {
      command: "bash ../scripts/e2e-api.sh",
      url: `http://127.0.0.1:${API_PORT}/healthz`,
      env: { E2E_API_PORT: String(API_PORT) },
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: "pnpm build && pnpm start -p 3100",
      url: "http://localhost:3100",
      env: { NEXT_PUBLIC_API_URL: `http://127.0.0.1:${API_PORT}` },
      reuseExistingServer: false,
      timeout: 180_000,
    },
  ],
});
