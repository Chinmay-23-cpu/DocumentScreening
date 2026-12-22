import { test, expect, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import path from "node:path";

const shots=path.resolve(".local","walkthrough");
async function shot(page:Page,name:string){mkdirSync(shots,{recursive:true});await page.screenshot({path:path.join(shots,name+".png")})}
async function newCase(page:Page){
  await page.getByRole("button",{name:"Review pending",exact:true}).first().click();
  await page.getByRole("button",{name:"New case"}).click();
  await expect(page).toHaveURL(/#C-/);
  await page.getByRole("button",{name:"Synthetic demo"}).click();
  await expect(page.getByRole("button",{name:"Browse Secure Files"})).toBeEnabled();
}
async function openEvidence(page:Page, section:string) {
  const cid = new URL(page.url()).hash.slice(1);
  await expect(page.locator(".review-tools")).toHaveCount(0);
  await page.getByRole("button",{name:section,exact:true}).click();
  const row = page.getByRole("row").filter({has:page.getByRole("link",{name:cid})});
  await expect(row).toBeVisible();
  const actionLinks = await row.evaluate(tr =>
    Array.from(tr.querySelectorAll<HTMLAnchorElement>(".row-actions a")).map(a => {
      const r = a.getBoundingClientRect();
      const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return { text: a.textContent, same: top === a || a.contains(top), target: a.getAttribute("target"), href: a.getAttribute("href") };
    })
  );
  for (const link of actionLinks) {
    expect(link.same, `${link.text} link must not be covered by row overlay`).toBe(true);
    if (link.text === "Evidence") {
      expect(link.target).toBeNull();
      expect(link.href).toBe("#evidence/" + cid);
    } else if (link.text === "Report") {
      expect(link.target).toBe("_blank");
      expect(link.href).toContain("/api/cases/" + cid + "/report");
    }
  }
  await row.getByRole("link", { name: cid }).click();
  await expect(page).toHaveURL(new RegExp("#evidence/" + cid + "$"));
  await expect(page.getByRole("heading",{name:"Case evidence",exact:true})).toBeVisible();
  await expect(page.getByRole("heading",{name:new RegExp("^Case "+cid+"\\b")})).toBeVisible();
  const evidence = await page.context().newPage();
  await evidence.goto(page.url());
  await expect(evidence.getByRole("heading",{name:"Case evidence",exact:true})).toBeVisible();
  await expect(evidence.getByRole("heading",{name:new RegExp("^Case "+cid+"\\b")})).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("heading",{name:section,exact:true})).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("button",{name:"Add document to case"})).toBeVisible();
  return evidence;
}
async function sample(page:Page,id:string){
  const add = page.getByRole("button",{name:"Add document to case"});
  if (await add.isVisible()) await add.click();
  if(await page.getByRole("button",{name:"Synthetic demo"}).isVisible())await page.getByRole("button",{name:"Synthetic demo"}).click();
  await page.getByRole("button",{name:"load a sample"}).click();
  await page.getByLabel("Sample",{exact:true}).selectOption(id);
  await page.getByRole("button",{name:"Screen sample"}).click();
  await expect(page.getByRole("region",{name:"Screening result"})).toBeVisible({timeout:90000});
  await expect(page.getByText("Image processing failed.",{exact:false})).toHaveCount(0);
}
test.beforeEach(async({page})=>{
  await page.goto("/");
  await page.locator(".guest-auth-actions").getByRole("button",{name:"Sign in",exact:true}).click();
  await page.getByLabel("Password",{exact:true}).fill(process.env.FOLIO_BROWSER_PASSWORD!);
  await page.getByRole("button",{name:"Sign in"}).click();
  await expect(page.getByRole("heading",{name:"Document Intake & Verification",exact:true})).toBeVisible();
});
test("real OCR, linked evidence, human correction, reload and redacted report",async({page})=>{
  await expect(page.getByRole("region",{name:"Screening result"})).toHaveCount(0);
  await page.getByRole("button",{name:"Synthetic demo"}).click();
  await page.getByLabel("Image file").setInputFiles(path.resolve("samples/passport-clean.png"));
  await expect(page.getByRole("region",{name:"Screening result"})).toBeVisible({timeout:90000});
  const front=page.getByRole("img",{name:"Passport redacted document front"});
  await expect(front).toBeVisible();
  expect(await front.evaluate(el=>(el as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
  await page.getByRole("button",{name:"Compare with original document"}).click();
  const original=page.getByRole("img",{name:"Passport original document"});
  await expect.poll(()=>original.evaluate(el=>(el as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
  const originalStage=page.getByRole("group",{name:"Interactive original preview"});
  const screenedSheet=page.locator(".document-stage .document-orbit").first();
  const originalSheet=originalStage.locator(".document-orbit");
  const baseline=await screenedSheet.evaluate(el=>getComputedStyle(el).transform);
  await originalStage.press("ArrowRight");
  await expect(screenedSheet).not.toHaveCSS("transform",baseline);
  await originalStage.hover();
  await page.mouse.wheel(0,-120);
  await expect(page.getByLabel("Zoom level")).not.toHaveText("100%");
  await expect(originalSheet).toHaveCSS("transform",await screenedSheet.evaluate(el=>getComputedStyle(el).transform));
  await expect(originalSheet).toHaveCSS("width",await screenedSheet.evaluate(el=>getComputedStyle(el).width));
  await page.getByRole("button",{name:"Reset view"}).click();
  await page.getByRole("button",{name:"Hide original"}).click();
  await expect(original).toHaveCount(0);
  const stage=page.getByRole("group",{name:"Interactive document preview"});
  const sheet=stage.locator(".document-orbit");
  const initial=await sheet.evaluate(el=>getComputedStyle(el).transform);
  const bounds=(await stage.boundingBox())!;
  await page.mouse.move(bounds.x+bounds.width/2,bounds.y+bounds.height/2);
  await page.mouse.down();
  await page.mouse.move(bounds.x+bounds.width/2+60,bounds.y+bounds.height/2+25,{steps:4});
  await page.mouse.up();
  await expect(sheet).not.toHaveCSS("transform",initial);
  await page.mouse.wheel(0,-150);
  await expect(page.getByLabel("Zoom level")).not.toHaveText("100%");
  await page.getByRole("button",{name:"Reset view"}).click();
  await expect(sheet).toHaveCSS("transform",initial);
  await page.getByRole("button",{name:"Zoom in"}).click();
  await expect(page.getByLabel("Zoom level")).toHaveText("125%");
  // At a tilt and enlarged zoom, the projected targets still cover the painted boxes.
  await stage.focus();
  await stage.press("ArrowRight");
  await stage.press("ArrowRight");
  for (const index of [0,1]) {
    const box=(await stage.locator(".forensic-box").nth(index).boundingBox())!;
    const target=stage.locator(".forensic-mark polygon").nth(index);
    await expect.poll(async()=>{
      const hit=await target.boundingBox();
      return hit?Math.max(Math.abs(hit.x-box.x),Math.abs(hit.y-box.y),Math.abs(hit.width-box.width),Math.abs(hit.height-box.height)):Infinity;
    }).toBeLessThan(3);
    await target.hover();
    await expect(stage.locator(".forensic-callout").nth(index)).toContainText("#"+(index+1));
    await expect(stage.locator(".forensic-leader").nth(index)).toBeVisible();
  }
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
  await expect(report.getByText("Synthetic demo",{exact:true})).toBeVisible();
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
  await expect(page.getByText("AI Engine Online")).toHaveCount(0);
  await expect(page.getByText("900 KiB max")).toHaveCount(0);
  await page.screenshot({path:testInfo.outputPath("workspace-desktop.png")});
  await page.getByRole("button",{name:"Synthetic demo"}).click();
  for (const width of [768,390,320]) {
    await page.setViewportSize({width,height:844});
    await expect(page.getByRole("button",{name:"Browse Secure Files"})).toBeVisible();
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (width===390) await page.screenshot({path:testInfo.outputPath("workspace-mobile.png"),fullPage:true});
  }
  await page.getByLabel("Image file").setInputFiles({name:"notes.txt",mimeType:"text/plain",buffer:Buffer.from("demo")});
  await expect(page.getByRole("alert")).toContainText("synthetic PNG or JPEG");
  await expect(page.getByRole("region",{name:"Screening result"})).toHaveCount(0);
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
  await page.getByRole("button",{name:"Synthetic demo"}).click();
  await page.getByLabel("Image file").setInputFiles(path.resolve("samples/passport-clean.png"));
  try {
    await expect(page.getByRole("heading",{name:"Document Processing & AI Verification"})).toBeVisible();
    await expect(page.getByRole("progressbar")).toBeVisible();
    await expect(page.getByRole("heading",{name:"Upload file"})).toHaveCount(0);
    await expect(page.getByRole("region",{name:"Screening result"})).toHaveCount(0);
    await page.screenshot({path:testInfo.outputPath("processing.png")});
    await expect(page.getByRole("button",{name:"Cancel Verification"})).toBeVisible();
    await expect(page.locator(".scan-emblem")).toHaveCSS("animation-name","verification-spin");
  } finally { release(); }
  await expect(page.getByRole("region",{name:"Screening result"})).toBeVisible();
  await expect(page.getByRole("progressbar")).toHaveCount(0);
});


test("cancel restores upload and the same case accepts another document",async({page})=>{
  const upload = "**/api/cases/*/upload?*";
  // Hold transmission until the browser aborts the upload.
  await page.route(upload, () => {});
  const submitted = page.waitForRequest(request=>request.url().includes("/upload?"));
  await page.getByRole("button",{name:"Synthetic demo"}).click();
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

test("sidebar preference, case skeleton and inline sample transition",async({page})=>{
  await page.getByRole("button",{name:"Collapse sidebar"}).click();
  let releaseList!:()=>void;
  const listGate=new Promise<void>(resolve=>{releaseList=resolve;});
  await page.route("**/api/cases?view=history*",async route=>{await listGate;await route.continue();});
  await page.getByRole("button",{name:"History",exact:true}).click();
  try {
    await expect(page.locator(".preview-list")).toBeVisible();
    await expect(page.getByRole("button",{name:"Expand sidebar"})).toBeVisible();
  } finally {releaseList();}
  await expect(page.locator(".preview-list")).toHaveCount(0);
  await page.locator("#workspace-nav").getByRole("button",{name:"Upload",exact:true}).click();
  await page.getByRole("button",{name:"Expand sidebar"}).click();
  if(await page.getByRole("button",{name:"Synthetic demo"}).isVisible())await page.getByRole("button",{name:"Synthetic demo"}).click();
  await page.getByRole("button",{name:"load a sample"}).click();
  let releaseSample!:()=>void;
  const sampleGate=new Promise<void>(resolve=>{releaseSample=resolve;});
  await page.route("**/api/cases/*/samples?*",async route=>{await sampleGate;await route.continue();});
  await page.getByRole("button",{name:"Screen sample"}).click();
  try {
    await expect(page.getByRole("button",{name:"Cancel Verification"})).toBeVisible();
    await expect(page.locator(".workspace-rail")).toBeVisible();
    expect((await page.locator(".work-body").boundingBox())!.x).toBeGreaterThan(0);
  } finally {releaseSample();}
  await expect(page.locator(".result-card")).toBeVisible();
  await expect(page.getByRole("button",{name:"Collapse sidebar"})).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  await page.getByRole("button",{name:"Toggle navigation"}).click();
  await expect(page.getByRole("navigation")).toBeVisible();
  await page.getByRole("button",{name:"Toggle navigation"}).click();
  await expect(page.getByRole("navigation")).toBeHidden();
});
test("ForgeCatch login cycles specimen images and responds to hover",async({page},testInfo)=>{
  await expect(page.locator(".rail-brand strong")).toHaveText("ForgeCatch");
  await page.getByRole("button",{name:"Sign out"}).click();
  await expect(page.getByRole("heading",{name:"Document screening workspace",exact:true})).toBeVisible();
  const guestAuth=page.locator(".guest-auth-actions");
  await guestAuth.getByRole("button",{name:"Sign up",exact:true}).click();
  await expect(page.getByLabel("Password",{exact:true})).toBeVisible();
  await page.getByRole("button",{name:"Back to guest dashboard"}).click();
  await expect(page.getByRole("heading",{name:"Document screening workspace",exact:true})).toBeVisible();
  await guestAuth.getByRole("button",{name:"Sign in",exact:true}).click();
  await expect(page.getByLabel("Password",{exact:true})).toBeVisible();
  await expect(page).toHaveTitle(/ForgeCatch/);
  await expect(page.getByText("BIET · CSE")).toHaveCount(0);
  await expect(page.getByRole("img",{name:"Aadhaar specimen"})).toBeVisible();
  await expect(page.getByRole("img",{name:"PAN specimen"})).toBeVisible({timeout:10000});
  const visa = page.getByRole("img",{name:"Visa specimen"});
  await expect.poll(()=>visa.evaluate(el=>(el as HTMLImageElement).naturalWidth),{timeout:10000}).toBeGreaterThan(0);
  const stage=page.locator(".showcase-stage");
  await stage.hover({position:{x:80,y:65}});
  await expect(page.locator(".showcase-card")).toHaveCSS("animation-name","none");
  await expect(page.locator(".showcase-tilt")).not.toHaveCSS("transform","none");
  await expect(page.getByRole("group",{name:"Select document specimen"})).toHaveCount(0);
  await expect(page.getByText("Image credits")).toHaveCount(0);
  await expect(page.getByText("Synthetic demo",{exact:true})).toHaveCount(0);
  await expect(page.getByText("Local processing",{exact:true})).toHaveCount(0);
  await page.screenshot({path:testInfo.outputPath("forgecatch-login.png")});
});

test("detection layers replace the rotated card face",async({page})=>{
  await sample(page,"passport-portrait");
  const stage=page.getByRole("group",{name:"Interactive document preview"});
  await expect(stage.locator("img")).toBeVisible();
  await page.mouse.move(0,0);
  for (const arrow of await stage.locator(".forensic-leader").all()) await expect(arrow).toBeVisible();
  await expect(stage.locator(".forensic-callout")).toHaveCount(2);
  const idleTransform=await stage.locator(".document-orbit").evaluate(el=>getComputedStyle(el).transform);
  await expect(stage.locator(".document-orbit")).not.toHaveCSS("transform",idleTransform);
  await stage.press("ArrowRight");
  await page.getByRole("button",{name:"Zoom in"}).click();
  const transform=await stage.locator(".document-orbit").evaluate(el=>getComputedStyle(el).transform);
  const picker=page.getByRole("complementary",{name:"Detection steps"});
  const steps=picker.getByRole("button");
  await expect(steps).toHaveCount(11);
  await expect(steps.first()).toHaveAccessibleName("Submitted image");
  await expect(steps.last()).toHaveAttribute("aria-current","step");
  expect((await picker.boundingBox())!.x).toBeGreaterThan((await stage.boundingBox())!.x);
  for (const step of await steps.all()) {
    const label=await step.locator("span").last().innerText();
    await step.locator(".layer-number").click();
    await expect(step).toHaveAttribute("aria-current","step");
    await expect(stage.locator("img")).toBeVisible();
    await expect(stage.locator(".document-orbit")).toHaveCSS("transform",transform);
    if (label==="Display threshold image") {
      const values=await stage.locator("img").evaluate(el=>{
        const canvas=document.createElement("canvas");
        canvas.width=el.naturalWidth;
        canvas.height=el.naturalHeight;
        const ctx=canvas.getContext("2d")!;
        ctx.drawImage(el,0,0);
        const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data;
        return Array.from(new Set(pixels)).sort((a,b)=>a-b);
      });
      expect(values).toEqual([0,255]);
    }
  }
});
