import { defineConfig } from "@playwright/test";

// End-to-end tests drive the REAL application (Docker stack: frontend :3000, backend :8000)
// in the locally installed Google Chrome. They make live Cloudflare calls, so they are run
// deliberately (`npm run test:e2e`), never as part of `npm test`.
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 60_000 },
  reporter: [["list"]],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3000",
    channel: "chrome",
    headless: true,
    viewport: { width: 1440, height: 900 },
    trace: "off",
  },
});
