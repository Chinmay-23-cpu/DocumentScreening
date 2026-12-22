import { defineConfig } from "@playwright/test";
import { existsSync, mkdtempSync, mkdirSync } from "node:fs";
import { randomBytes } from "node:crypto";
import path from "node:path";

// Each run owns a new local database and test-only credentials. Never reuse a reviewer's running service.
mkdirSync(".local/browser-tests",{ recursive:true });
const data=mkdtempSync(path.resolve(".local/browser-tests/run-"));
const python=process.env.SCREENING_PYTHON || (process.platform==="win32"?".venv/Scripts/python.exe":".venv/bin/python");
const password=process.env.FOLIO_BROWSER_PASSWORD || randomBytes(18).toString("hex");
process.env.FOLIO_BROWSER_PASSWORD=password;
const chrome=process.platform==="linux"?"/usr/bin/google-chrome":"C:/Program Files/Google/Chrome/Application/chrome.exe";
const executablePath=process.env.PLAYWRIGHT_EXECUTABLE || (existsSync(chrome)?chrome:undefined);
export default defineConfig({
  testDir:"browser-tests", timeout:240000, expect:{timeout:15000}, workers:1,
  reporter:"list", use:{baseURL:"http://127.0.0.1:8031",viewport:{width:1440,height:1000},launchOptions:{executablePath},trace:"retain-on-failure"},
  webServer:{command:`"${python}" -m uvicorn screening.api:app --host 127.0.0.1 --port 8031`,url:"http://127.0.0.1:8031/health",reuseExistingServer:false,timeout:120000,
    env:{SCREENING_DATA:data,SCREENING_REVIEWER_PASSWORD:password,SCREENING_RECORDS:"on"}}
});
