import { test, expect, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import path from "node:path";

const shots=path.resolve("docs","walkthrough");
async function shot(page:Page,name:string){mkdirSync(shots,{recursive:true});await page.screenshot({path:path.join(shots,name+".png")})}
async function newCase(page:Page){
  await page.getByRole("button",{name:"Review pending",exact:true}).first().click();
  await page.getByRole("button",{name:"New case"}).click();
  await expect(page).toHaveURL(/#C-/);
  await expect(page.getByRole("button",{name:"Browse Secure Files"})).toBeEnabled();
}
async function openEvidence(page:Page, section:string) {
  const cid = new URL(page.url()).hash.slice(1);
  await expect(page.locator(".review-tools")).toHaveCount(0);
  await page.getByRole("button",{name:section,exact:true}).click();
  const row = page.getByRole("row").filter({has:page.getByRole("link",{name:cid})});
  const popup = page.waitForEvent("popup");
  await row.click();
  const evidence = await popup;
  await expect(evidence.getByRole("heading",{name:"Case evidence",exact:true})).toBeVisible();
  await expect(evidence.getByRole("heading",{name:"Case "+cid,exact:true})).toBeVisible();
  await expect(page.getByRole("heading",{name:section,exact:true})).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("button",{name:"Add document to case"})).toBeVisible();
  return evidence;
}
async function sample(page:Page,id:string){
  const add = page.getByRole("button",{name:"Add document to case"});
  if (await add.isVisible()) await add.click();
  await page.getByRole("button",{name:"load a sample"}).click();
  await page.getByLabel("Sample",{exact:true}).selectOption(id);
  await page.getByRole("button",{name:"Screen sample"}).click();
  await expect(page.getByRole("heading",{name:"3D document preview"})).toBeVisible({timeout:90000});
  await expect(page.getByText("Image processing failed.",{exact:false})).toHaveCount(0);
}
test.beforeEach(async({page})=>{
  await page.goto("/");
  await page.getByLabel("Password",{exact:true}).fill(process.env.FOLIO_BROWSER_PASSWORD!);
  await page.getByRole("button",{name:"Sign in"}).click();
  await expect(page.getByRole("heading",{name:"Document Intake & Verification",exact:true})).toBeVisible();
});
test("real OCR, linked evidence, human correction, reload and redacted report",async({page})=>{
  await expect(page.getByRole("heading",{name:"3D document preview"})).toHaveCount(0);
  await page.getByLabel("Image file").setInputFiles(path.resolve("samples/passport-clean.png"));
  await expect(page.getByRole("heading",{name:"3D document preview"})).toBeVisible({timeout:90000});
  const intake=page;
  await sample(intake,"visa-clean");
  await sample(intake,"aadhaar-clean");
  page = await openEvidence(intake,"History");
  await page.getByRole("button",{name:"Passport 1"}).click();
  await expect(page.getByRole("img",{name:"Passport redacted review image"})).toBeVisible();
  await page.getByRole("button",{name:"Extracted fields"}).click();
  const fields=page.locator(".field-row");
  await expect(fields.filter({hasText:"Nationality"})).toBeVisible();
  await page.getByRole("button",{name:"Highlight nationality"}).click();
  const overlay=page.getByTestId("region-overlay");
  await expect(overlay).toBeVisible();
  const image=page.getByRole("img",{name:"Passport redacted review image"});
  const imageBox=await image.boundingBox(),overlayBox=await overlay.boundingBox();
  expect(overlayBox!.x).toBeGreaterThanOrEqual(imageBox!.x);
  expect(overlayBox!.x+overlayBox!.width).toBeLessThanOrEqual(imageBox!.x+imageBox!.width+1);
  expect(overlayBox!.y).toBeGreaterThanOrEqual(imageBox!.y);
  expect(overlayBox!.y+overlayBox!.height).toBeLessThanOrEqual(imageBox!.y+imageBox!.height+1);
  const cid=new URL(intake.url()).hash.slice(1);
  const evidence=(await (await page.request.get("/api/cases/"+cid)).json()).documents[0];
  const [x,y,w,h]=evidence.fields.nationality.region;
  expect(Math.abs(overlayBox!.x-imageBox!.x-imageBox!.width*x/evidence.width)).toBeLessThan(2);
  expect(Math.abs(overlayBox!.y-imageBox!.y-imageBox!.height*y/evidence.height)).toBeLessThan(2);
  expect(Math.abs(overlayBox!.width-imageBox!.width*w/evidence.width)).toBeLessThan(2);
  expect(Math.abs(overlayBox!.height-imageBox!.height*h/evidence.height)).toBeLessThan(2);
  await page.getByRole("button",{name:"Overlays"}).click();
  await expect(overlay).toHaveCount(0);
  await page.getByRole("button",{name:"Correct nationality"}).click();
  const printed=await page.getByLabel("Nationality",{exact:true}).inputValue();
  await page.getByLabel("Nationality",{exact:true}).fill(printed);
  await page.getByRole("button",{name:"Save change"}).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.getByRole("button",{name:"Passport 1"}).click();
  await page.getByRole("button",{name:"Comparison"}).click();
  await expect(page.locator(".finding").first()).toBeVisible();
  await shot(page,"01-linked-case");
  await page.getByRole("button",{name:"Record review"}).click();
  await page.getByLabel("Disposition",{exact:true}).selectOption("Clear");
  await page.getByLabel("Reason",{exact:true}).fill("Reviewed the linked synthetic samples and printed fields.");
  await page.getByRole("button",{name:"Save review"}).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.reload();
  await expect(page.getByText("Reviewed the linked synthetic samples and printed fields.")).toBeVisible();
  const popup=page.waitForEvent("popup");
  await page.getByRole("link",{name:"Report"}).click();
  const report=await popup;
  await expect(report.getByText("Synthetic demo · BIET CSE")).toBeVisible();
  await expect(report.getByText("Reviewed the linked synthetic samples and printed fields.",{exact:false})).toBeVisible();
  await report.close();
  await page.getByRole("button",{name:"History",exact:true}).click();
  await expect(page.locator("tbody tr").first()).toBeVisible();
});
test("pixel anomaly, benign poor capture, Simulated exact hit, and saved escalation",async({page})=>{
  await newCase(page);
  await sample(page,"passport-portrait");
  const intake=page;
  page=await openEvidence(intake,"Review pending");
  const anomaly=page.locator(".finding").filter({hasText:/portrait/i}).first();
  await anomaly.locator("summary").click();
  await anomaly.getByRole("button",{name:"Highlight region"}).click();
  await expect(page.getByTestId("region-overlay")).toBeVisible();
  await page.getByRole("button",{name:"Heatmap"}).click();
  await expect(page.getByTestId("heat-cell").first()).toBeVisible();
  await shot(page,"02-visual-evidence");
  await sample(intake,"passport-blur");
  await page.reload();
  await expect(page.getByText("Needs review",{exact:false}).first()).toBeVisible();
  await shot(page,"03-inconclusive");
  await sample(intake,"passport-hit");
  await page.reload();
  await expect(page.locator(".finding").filter({hasText:/Simulated/i}).filter({hasText:/confirmed/i}).first()).toBeVisible();
  await expect(page.locator(".score").first().getByText("High",{exact:true})).toBeVisible();
  await page.getByRole("button",{name:"Record review"}).click();
  await page.getByLabel("Disposition",{exact:true}).selectOption("Escalate");
  await page.getByLabel("Reason",{exact:true}).fill("Escalated the confirmed Simulated record for further review.");
  await page.getByRole("button",{name:"Save review"}).click();
  await expect(page.locator(".decision").getByText("Escalate",{exact:true})).toBeVisible();
  await shot(page,"04-recorded-disposition");
  const cid = new URL(intake.url()).hash.slice(1);
  const flagged = await openEvidence(intake,"Flagged");
  await expect(flagged.locator(".decision").getByText("Escalate",{exact:true})).toBeVisible();
  await intake.getByRole("button",{name:"Review pending",exact:true}).click();
  await expect(intake.getByRole("heading",{name:"Review pending",exact:true})).toBeVisible();
  await expect(intake.getByRole("link",{name:cid})).toHaveCount(0);
});
test("workspace fits desktop and mobile and rejects unsupported input inline",async({page},testInfo)=>{
  await page.setViewportSize({width:920,height:722});
  await page.evaluate(()=>document.fonts.ready);
  await expect(page.getByText("AI Engine Online")).toBeVisible();
  await page.screenshot({path:testInfo.outputPath("workspace-desktop.png")});
  for (const width of [768,390,320]) {
    await page.setViewportSize({width,height:844});
    await expect(page.getByRole("button",{name:"Browse Secure Files"})).toBeVisible();
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (width===390) await page.screenshot({path:testInfo.outputPath("workspace-mobile.png"),fullPage:true});
  }
  await page.getByLabel("Image file").setInputFiles({name:"notes.txt",mimeType:"text/plain",buffer:Buffer.from("demo")});
  await expect(page.getByRole("alert")).toContainText("synthetic PNG or JPEG");
  await expect(page.getByRole("heading",{name:"3D document preview"})).toHaveCount(0);
  await expect(page).not.toHaveURL(/#C-/);
});


test("upload, processing and result occupy the same workspace",async({page},testInfo)=>{
  await page.setViewportSize({width:916,height:722});
  let release!: () => void;
  const gate = new Promise<void>(resolve => {release=resolve;});
  await page.route("**/api/cases/*/upload?*",async route=>{
    await gate;
    await route.continue();
  });
  await page.getByLabel("Image file").setInputFiles(path.resolve("samples/passport-clean.png"));
  try {
    await expect(page.getByRole("heading",{name:"Document Processing & AI Verification"})).toBeVisible();
    await expect(page.getByRole("progressbar")).toBeVisible();
    await expect(page.getByRole("heading",{name:"Upload file"})).toHaveCount(0);
    await expect(page.getByRole("heading",{name:"3D document preview"})).toHaveCount(0);
    await page.screenshot({path:testInfo.outputPath("processing.png")});
    await expect(page.getByRole("button",{name:"Cancel Verification"})).toBeVisible();
    await expect(page.locator(".scan-emblem")).toHaveCSS("animation-name","verification-spin");
  } finally { release(); }
  await expect(page.getByRole("heading",{name:"3D document preview"})).toBeVisible();
  await expect(page.getByRole("progressbar")).toHaveCount(0);
});


test("cancel restores upload and the same case accepts another document",async({page})=>{
  const upload = "**/api/cases/*/upload?*";
  // Hold transmission until the browser aborts the upload.
  await page.route(upload, () => {});
  const submitted = page.waitForRequest(request=>request.url().includes("/upload?"));
  await page.getByLabel("Image file").setInputFiles(path.resolve("samples/passport-clean.png"));
  const request=await submitted;
  const url=page.url();
  const aborted = page.waitForEvent("requestfailed", event=>event===request);
  await page.getByRole("button",{name:"Cancel Verification"}).click();
  await expect(page.getByRole("button",{name:"Browse Secure Files"})).toBeEnabled();
  await expect(page.getByRole("heading",{name:"Upload file"})).toBeVisible();
  await expect(page.locator(".verification-card,.result-card,.review-tools")).toHaveCount(0);
  await expect(page).toHaveURL(url);
  await aborted;
  await page.unroute(upload);
  const cid=new URL(url).hash.slice(1);
  expect((await (await page.request.get("/api/cases/"+cid)).json()).documents).toHaveLength(0);
  expect(request.url()).toContain("verification_id=");
  await sample(page,"passport-clean");
  expect((await (await page.request.get("/api/cases/"+cid)).json()).documents).toHaveLength(1);
});
