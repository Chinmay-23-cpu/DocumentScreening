import { expect, test } from "@playwright/test";

test("preferences carry through guest, sign-in and screening",async({page})=>{
  await page.goto("/");
  await page.getByLabel("Language",{exact:true}).selectOption("hi");
  await expect(page.getByRole("heading",{name:"दस्तावेज़ जाँच कार्यक्षेत्र"})).toBeVisible();
  await page.getByRole("button",{name:"गहरी थीम"}).click();
  await page.locator(".guest-auth-actions").getByRole("button",{name:"साइन इन करें"}).click();
  await page.getByLabel("पासवर्ड",{exact:true}).fill(process.env.FOLIO_BROWSER_PASSWORD!);
  await expect(page.getByRole("combobox")).toHaveCount(0);
  await page.getByRole("button",{name:"साइन इन करें",exact:true}).click();
  await page.getByLabel("भाषा",{exact:true}).selectOption("kn");
  await expect(page.getByRole("heading",{name:"ದಾಖಲೆ ಸ್ವೀಕಾರ ಮತ್ತು ದೃಢೀಕರಣ"})).toBeVisible();
  await page.reload();
  await expect(page.getByRole("heading",{name:"ದಾಖಲೆ ಸ್ವೀಕಾರ ಮತ್ತು ದೃಢೀಕರಣ"})).toBeVisible();
  await expect(page.locator("html")).toHaveAttribute("data-theme","light");
  await page.locator(".demo-row button").click();
  await page.getByRole("button",{name:"ಮಾದರಿ ಲೋಡ್ ಮಾಡಿ"}).click();
  await page.getByLabel("ಮಾದರಿ",{exact:true}).selectOption("passport-portrait");
  await page.getByRole("button",{name:"ಮಾದರಿ ಪರಿಶೀಲಿಸಿ"}).click();
  await expect(page.getByRole("heading",{name:"ಪರಿಶೀಲನೆಯ ಹಂತಗಳು"})).toBeVisible();
  await page.getByRole("button",{name:"ಮಿತಿ ಆಧಾರಿತ ಚಿತ್ರ",exact:true}).click();
  await page.getByLabel("ಭಾಷೆ",{exact:true}).selectOption("en");
  await expect(page.getByRole("button",{name:"Display threshold image"})).toHaveAttribute("aria-current","step");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme","light");
  await expect(page.getByLabel("Language",{exact:true})).toHaveValue("en");
});

test("mobile guest and sign-in controls fit with reduced motion",async({page})=>{
  await page.setViewportSize({width:360,height:780});
  await page.emulateMedia({reducedMotion:"reduce"});
  await page.goto("/");
  await page.getByLabel("Language",{exact:true}).selectOption("kn");
  await page.locator(".guest-auth-actions").getByRole("button",{name:"ಸೈನ್ ಇನ್ ಮಾಡಿ"}).click();
  await expect(page.getByLabel("ಪಾಸ್‌ವರ್ಡ್")).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  await page.getByRole("button",{name:"ಗಾಢ ಥೀಮ್"}).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme","light");
});

test("saved findings and 3D callouts change language with their measurements intact",async({page})=>{
  const explanation="Inset vertical edge spans 87% of the portrait band (threshold 68%).";
  const finding={rule_id:"visual.portrait",explanation,outcome:"fail",severity:"warning",source:"OpenCV fictional layout",
    action:"Inspect the highlighted evidence.",group:"visual",points:15,version:"1",region:[55,185,230,235]};
  const doc={id:"D-test",type:"Passport",width:1200,height:820,version:1,has_preview:true,
    fields:{name:{value:"MARA VALE",confidence:98,review_state:"extracted"}},findings:[finding],attempts:[]};
  await page.route("**/api/me",route=>route.fulfill({json:{username:"reviewer",role:"reviewer"}}));
  await page.route("**/api/cases/C-test",route=>route.fulfill({json:{id:"C-test",version:1,created_at:"2026-12-01T00:00:00Z",
    documents:[doc],decisions:[],events:[],findings:[],score:null}}));
  await page.route("**/documents/D-test/preview*",route=>route.fulfill({path:"samples/passport-portrait.png",contentType:"image/png"}));
  await page.goto("/#evidence/C-test");
  await expect(page.getByText(explanation,{exact:true})).toBeVisible();
  await page.getByRole("combobox",{name:"Language"}).selectOption("hi");
  const translated=page.locator(".finding summary strong");
  await expect(translated).toContainText("फ़ोटो पट्टी के 87%");
  await translated.click();
  await expect(page.locator(".finding-detail")).toContainText("चिह्नित साक्ष्य की जाँच करें।");
  await page.getByRole("combobox",{name:"भाषा"}).selectOption("kn");
  await expect(translated).toContainText("ಭಾವಚಿತ್ರ ಪಟ್ಟಿಯ 87%");
  await page.getByRole("button",{name:"ಹೊರತೆಗೆದ ಕ್ಷೇತ್ರಗಳು"}).click();
  await expect(page.locator(".field-row b")).toHaveText("MARA VALE");
  await page.getByRole("link",{name:"ಪರಿಶೀಲನಾ ಕಾರ್ಯಕ್ಷೇತ್ರ ತೆರೆಯಿರಿ"}).click();
  const marker=page.locator(".forensic-mark").nth(1);
  await marker.focus();
  await expect(page.locator(".forensic-callout.lower")).toContainText("ಭಾವಚಿತ್ರ ಪಟ್ಟಿಯ 87%");
  await page.getByRole("combobox",{name:"ಭಾಷೆ"}).selectOption("hi");
  await marker.focus();
  await expect(page.locator(".forensic-callout.lower")).toContainText("फ़ोटो पट्टी के 87%");
});
