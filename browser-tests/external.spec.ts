import { execFileSync } from "node:child_process";
import { test, expect, type Page } from "@playwright/test";
import { mkdirSync, readFileSync } from "node:fs";
import path from "node:path";
import type { Case } from "../ui/api";

const sample = (name: string) =>
  path.resolve("ocr_module/tests/data/" + name + ".png");
const shot = async (page: Page, name: string) => {
  mkdirSync(".local/walkthrough", { recursive: true });
  await page.screenshot({ path: ".local/walkthrough/" + name + ".png" });
};
test.beforeEach(async ({ page }) => {
  page.setDefaultTimeout(15000);
  await page.goto("/#signin");
  await expect(page.locator(".login-form h2")).toHaveCSS("opacity", "1");
  await shot(page, "login");
  await page
    .getByLabel("Password", { exact: true })
    .fill(process.env.FOLIO_BROWSER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(
    page.getByRole("button", { name: /Aadhaar Card/ }),
  ).toBeVisible();
});
test("Aadhaar drop, replacement, duplicate detection, rotation and cancellation", async ({
  page,
}) => {
  await page.mouse.move(0, 0);
  await expect(page.locator(".workspace-header h1")).toHaveCSS("opacity", "1");
  await shot(page, "upload");
  await expect(page.locator(".dropzone")).toHaveCount(2);
  await expect(page.getByText("Start Verification")).toBeDisabled();
  const transfer = await page.evaluateHandle(
    (b) => {
      const d = new DataTransfer();
      d.items.add(
        new File(
          [Uint8Array.from(atob(b), (c) => c.charCodeAt(0))],
          "front.png",
          { type: "image/png" },
        ),
      );
      return d;
    },
    readFileSync(sample("aadhaar_secure_clean")).toString("base64"),
  );
  await page
    .locator(".dropzone")
    .first()
    .dispatchEvent("drop", { dataTransfer: transfer });
  await page
    .getByLabel("Back Side", { exact: true })
    .setInputFiles(sample("aadhaar_secure_clean"));
  await page.getByText("Start Verification").click();
  await expect(page.getByRole("alert")).toContainText("Duplicate images");
  await page.getByRole("button", { name: "Remove" }).last().click();
  await expect(page.getByText("Start Verification")).toBeDisabled();
  await page
    .getByLabel("Back Side", { exact: true })
    .setInputFiles(sample("aadhaar_secure_mismatch"));
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Replace" }).last().click();
  await (await chooser).setFiles(sample("aadhaar_xml_yob"));
  await page.getByText("Start Verification").click();
  await expect(page.getByText("Cancel Verification")).toBeVisible();
  await expect(page.locator(".texture canvas")).toBeVisible();
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Flip" }).click();
  await expect(
    page.getByRole("group", { name: "Document back preview" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect(page.getByLabel("Zoom level")).toHaveText("125%");
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await expect(page.getByLabel("Zoom level")).toHaveText("100%");
  await page
    .getByRole("group", { name: "Document front preview" })
    .press("ArrowRight");
  await expect(page.locator(".step-title").first()).toContainText("Passed");
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await shot(page, "processing");
  await page.getByText("Cancel Verification").click();
  await expect(page.getByRole("alert")).toContainText("cancelled");
  await page.reload();
  await expect(page.locator(".dropzone")).toHaveCount(2);
});
test("PAN local OCR, evidence, saved review and redacted report", async ({
  page,
}) => {
  await page.getByText("PAN Card", { exact: false }).first().click();
  await expect(page.locator(".dropzone")).toHaveCount(1);
  await page
    .getByLabel("PAN image", { exact: true })
    .setInputFiles(sample("pan_clean"));
  await page.getByText("Start Verification").click();
  await expect(page.locator(".step-title")).toHaveCount(12);
  await expect(
    page.getByRole("region", { name: "Verification result" }),
  ).toBeVisible({ timeout: 150000 });
  await expect(page.locator(".conclusion")).not.toContainText(
    "Processing failed",
  );
  await page
    .getByText("Image Quality Assessment", { exact: false })
    .first()
    .click();
  await expect(page.locator(".step-details")).toContainText("Sharpness");
  await page.getByLabel("Image layer").selectOption("edges");
  await expect(page.getByLabel("Image layer")).toHaveValue("edges");
  await page.getByLabel("Image layer").selectOption("");
  await page.getByText("OCR Extraction", { exact: false }).first().click();
  await expect(page.locator(".step-details")).toContainText("PAN number");
  await shot(page, "inspection");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot(page, "mobile-result");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.reload();
  await expect(page.locator(".texture").locator("canvas, img")).toBeVisible({timeout: 150000});
  await page.getByText("Review case", { exact: true }).click();
  await page.getByLabel("Review note").fill("Check the document manually.");
  await page.getByText("Save note").click();
  await expect(page.locator(".review-notes p")).toContainText(
    "Check the document manually.",
  );
  const opened = page.waitForEvent("popup");
  await page.getByRole("link", { name: "Report", exact: true }).first().click();
  const report = await opened;
  await expect(report.getByText("Print / Save PDF")).toBeVisible();
  await expect(report.locator("body")).not.toContainText("ABCPS1234K");
  await expect(report.locator("body")).not.toContainText(
    "Check the document manually.",
  );
  await report.setViewportSize({ width: 1200, height: 900 });
  await shot(report, "report");
  expect((await report.pdf({ format: "A4" })).length).toBeGreaterThan(1000);
});
test("External intake fits mobile and preserves theme", async ({ page }) => {
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 890 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    if (width === 390)
      await page.screenshot({
        path: ".local/walkthrough/mobile-upload.png",
        fullPage: true,
      });
  }
});
test("Aadhaar job survives refresh with static preview and polling", async ({
  page,
}) => {
  await page.evaluate(() => {
    const get = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...args) {
      return type.startsWith("webgl")
        ? null
        : Reflect.apply(get, this, [type, ...args]);
    } as typeof get;
  });
  let polls = 0;
  await page.route("**/jobs/*/events", (route) => route.abort());
  page.on("response", (resp) => {
    if (
      resp.request().method() === "GET" &&
      /\/jobs\/[a-f0-9-]+$/.test(resp.url()) &&
      resp.ok()
    )
      polls++;
  });
  await page
    .getByLabel("Front Side", { exact: true })
    .setInputFiles(sample("aadhaar_secure_clean"));
  await page
    .getByLabel("Back Side", { exact: true })
    .setInputFiles(sample("aadhaar_xml_yob"));
  await page.getByText("Start Verification").click();
  await expect(page.getByRole("region", { name: "Verification in progress" })).toBeVisible();
  await expect(page.locator(".texture img")).toBeVisible();
  await expect.poll(() => polls, { timeout: 15000 }).toBeGreaterThan(0);
  await page.reload();
  await expect(page.locator(".texture").locator("canvas, img")).toBeVisible({timeout: 150000});
  await expect(
    page.getByRole("region", { name: "Verification result" }),
  ).toBeVisible({ timeout: 150000 });
  await expect(page.locator(".conclusion")).not.toContainText(
    /Processing failed|Checks passed/,
  );
  await page
    .getByRole("button", { name: /Document Classification/i })
    .click();
  await expect(page.locator(".step-details")).toContainText("Back classified");
  expect(polls).toBeGreaterThan(1);
});
test("Aadhaar rejects printed and QR mismatches and discards the live values", async ({
  page,
}) => {
  const python =
    process.platform === "win32"
      ? ".venv-ocr/Scripts/python.exe"
      : ".venv-ocr/bin/python";
  const dir = path.resolve(".local/browser-tests/qr-fixture");
  mkdirSync(dir, { recursive: true });
  execFileSync(python, [
    "-c",
    "import sys;from pathlib import Path;from ocr_module.tests.test_api import _make_front_and_back_pair;_make_front_and_back_pair(Path(sys.argv[1]),name_on_card='ROHAN VERMA',dob_on_card='29/11/1988')",
    dir,
  ]);
  await page
    .getByLabel("Front Side", { exact: true })
    .setInputFiles(path.join(dir, "aadhaar_front.png"));
  await page
    .getByLabel("Back Side", { exact: true })
    .setInputFiles(path.join(dir, "aadhaar_back.png"));
  await page.getByText("Start Verification").click();
  await expect(
    page.getByRole("heading", { name: "Rejected", exact: true }),
  ).toBeVisible({ timeout: 150000 });
  const table = page.locator(".aadhaar-fields");
  await expect(table).toBeVisible();
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  const overlay = page.locator(".card-annotation-layer");
  await expect(overlay).toHaveAttribute("data-facing-front", "true");
  await expect(overlay.locator(".card-callout").first()).toBeVisible();
  const canvas = page.locator(".texture canvas");
  await canvas.scrollIntoViewIfNeeded();
  const bounds = (await canvas.boundingBox())!;
  const cid = new URL(page.url()).hash.slice(1);
  const saved: Case = await (await page.request.get("/api/cases/" + cid)).json();
  const box = saved.screenings!.at(-1)!.assessment.comparison!.find((row) => row.key === "name")!.region!;
  const png = readFileSync(path.join(dir, "aadhaar_front.png"));
  const width = png.readUInt32BE(16);
  const height = png.readUInt32BE(20);
  const aspect = width / height;
  const compact = bounds.width < 700 || bounds.width / bounds.height < 1.05;
  const maxPillH = compact
    ? Math.max(
        ...(await overlay
          .locator(".card-callout")
          .evaluateAll((els) => els.map((el) => (el as HTMLElement).offsetHeight))),
        0,
      )
    : 0;
  const gutterX = compact ? 18 : Math.max(182, Math.min(256, bounds.width * 0.25));
  const gutterY = compact
    ? Math.max(76, Math.min(bounds.height * 0.32, Math.max(76, maxPillH + 22)))
    : Math.max(52, Math.min(88, bounds.height * 0.14));
  const halfFrustumH = 4 * Math.tan((17 * Math.PI) / 180);
  const halfFrustumW = (halfFrustumH * bounds.width) / bounds.height;
  const availWFrac = Math.max(0.36, (bounds.width - 2 * gutterX) / bounds.width);
  const availHFrac = Math.max(0.36, (bounds.height - 2 * gutterY) / bounds.height);
  const scale = Math.min(halfFrustumH * availHFrac, (halfFrustumW * availWFrac) / aspect);
  const projection = bounds.height / (2 * Math.tan((17 * Math.PI) / 180) * (4 - 0.0225 * scale));
  const cardLeft = bounds.x + bounds.width / 2 - scale * aspect * projection;
  const cardRight = bounds.x + bounds.width / 2 + scale * aspect * projection;
  const cardTop = bounds.y + bounds.height / 2 - scale * projection;
  const cardBottom = bounds.y + bounds.height / 2 + scale * projection;
  const calloutCount = await overlay.locator(".card-callout").count();
  for (let i = 0; i < calloutCount; i++) {
    const cb = (await overlay.locator(".card-callout").nth(i).boundingBox())!;
    const overlapsCard =
      cb.x < cardRight && cb.x + cb.width > cardLeft && cb.y < cardBottom && cb.y + cb.height > cardTop;
    expect(overlapsCard).toBe(false);
  }
  await page.getByRole("button", { name: "Back", exact: true }).click();
  await expect(overlay).toHaveAttribute("data-facing-front", "false");
  await expect(overlay).toHaveCSS("visibility", "hidden");
  await page.getByRole("button", { name: "Front", exact: true }).click();
  await expect(overlay).toHaveAttribute("data-facing-front", "true");
  await canvas.scrollIntoViewIfNeeded();
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const fresh = (await canvas.boundingBox())!;
  const freshCompact = fresh.width < 700 || fresh.width / fresh.height < 1.05;
  const fMaxPillH = freshCompact
    ? Math.max(
        ...(await overlay
          .locator(".card-callout")
          .evaluateAll((els) => els.map((el) => (el as HTMLElement).offsetHeight))),
        0,
      )
    : 0;
  const fgx = freshCompact ? 18 : Math.max(182, Math.min(256, fresh.width * 0.25));
  const fgy = freshCompact
    ? Math.max(76, Math.min(fresh.height * 0.32, Math.max(76, fMaxPillH + 22)))
    : Math.max(52, Math.min(88, fresh.height * 0.14));
  const fHalfW = (halfFrustumH * fresh.width) / fresh.height;
  const fScale = Math.min(
    halfFrustumH * Math.max(0.36, (fresh.height - 2 * fgy) / fresh.height),
    (fHalfW * Math.max(0.36, (fresh.width - 2 * fgx) / fresh.width)) / aspect,
  );
  const fProj = fresh.height / (2 * Math.tan((17 * Math.PI) / 180) * (4 - 0.0225 * fScale));
  const x = fresh.x + fresh.width / 2 + ((box[0] + box[2]) / width - 1) * fScale * aspect * fProj;
  const y = fresh.y + fresh.height / 2 + ((box[1] + box[3]) / height - 1) * fScale * fProj;
  await page.mouse.click(x, y);
  await expect(table.locator('tr[aria-current="true"]')).toContainText("Name");
  await expect(table.locator(".compare-MISMATCH")).toHaveCount(2);
  await expect(table.locator(".compare-MATCH")).toHaveCount(3);
  await expect(table).toContainText("Postal PIN");
  await expect(table).toContainText("ROHAN VERMA");
  await expect(table).toContainText("AARAV MEHTA");
  await expect(table).toContainText("29/11/1988");
  await expect(table).toContainText("14-05-1992");
  await expect(table).toContainText("•••• 0124");
  await expect(table).not.toContainText("2345 6789");
  await page.evaluate(() => window.scrollTo(0, 0));
  await shot(page, "aadhaar-rejected");
  await table.getByText("ROHAN VERMA", { exact: false }).click();
  await expect(page.locator(".step-title").nth(9)).toHaveAttribute(
    "aria-expanded",
    "true",
  );
  await page.setViewportSize({ width: 390, height: 844 });
  await table.scrollIntoViewIfNeeded();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await table.screenshot({
    path: ".local/walkthrough/aadhaar-comparison-mobile.png",
  });
  await page.reload();
  await page.getByRole("button", { name: "Comparison", exact: true }).click();
  await expect(table).toContainText("Values are visible only during this inspection.");
  await expect(table).toContainText("AARAV MEHTA");
  await expect(table.locator(".compare-MISMATCH")).toHaveCount(2);
  await page.getByText("Review case", { exact: true }).click();
  await expect(
    page.getByText(/Clearance requires a matching rescan/),
  ).toBeVisible();
  await page.getByText("Record review", { exact: true }).click();
  await expect(
    page
      .getByLabel("Disposition", { exact: true })
      .locator("option[value=Clear]"),
  ).toHaveCount(0);
});
test("Precheck blocks blurry uploads until replaced with a clear image", async ({
  page,
}) => {
  const python =
    process.platform === "win32"
      ? ".venv/Scripts/python.exe"
      : ".venv/bin/python";
  const blurredBase64 = execFileSync(
    python,
    [
      "-c",
      "import base64,cv2; im=cv2.imread('ocr_module/tests/data/pan_clean.png'); bl=cv2.GaussianBlur(im,(25,25),9.0); print(base64.b64encode(cv2.imencode('.jpg',bl)[1]).decode())",
    ],
    { encoding: "utf8" },
  ).trim();
  await page.getByText("PAN Card", { exact: false }).first().click();
  await page.getByLabel("PAN image", { exact: true }).setInputFiles({
    name: "blurry.jpg",
    mimeType: "image/jpeg",
    buffer: Buffer.from(blurredBase64, "base64"),
  });
  await expect(page.locator(".precheck-pill.bad")).toContainText("Blurry");
  await expect(page.getByRole("alert")).toContainText(/clear/i);
  await expect(page.getByRole("button", { name: "Start Verification" })).toBeDisabled();
  await page
    .getByLabel("PAN image", { exact: true })
    .setInputFiles(sample("pan_clean"));
  await expect(page.locator(".precheck-pill.good")).toContainText("Clear");
  await expect(page.getByRole("button", { name: "Start Verification" })).toBeEnabled();
});
