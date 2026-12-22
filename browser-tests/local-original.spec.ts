import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import {test,expect} from "@playwright/test";

// Keep personal images and text out of traces, screenshots and test reports.
test.use({trace:"off",screenshot:"off",video:"off"});
test.skip(!existsSync("ssim_dataset/manifest.csv"),"Private demo library unavailable");
test("local original detection, comparison and linked rescan",async({page})=>{
 const python=process.platform==="win32"?".venv/Scripts/python.exe":".venv/bin/python"
 const paths=JSON.parse(execFileSync(python,["-c",`
import json,csv
rows=list(csv.DictReader(open("ssim_dataset/manifest.csv")))
r=next(r for r in rows if r['document']=='aadhaar_front' and 'dob' in r['reason'].lower())
back=next(item['reference_path'] for item in rows if item['document']=='aadhaar_back' and item['reference_person']==r['reference_person'])
print(json.dumps([r['image_path'],r['reference_path'],back]))
`],{encoding:"utf8"})).map((p:string)=>path.resolve("ssim_dataset",p))
 await page.goto("/#signin")
 await page.getByLabel("Password",{exact:true}).fill(process.env.FOLIO_BROWSER_PASSWORD!)
 await page.getByRole("button",{name:"Sign in",exact:true}).click()
 async function upload(index:number){
  await page.getByLabel("Front Side",{exact:true}).setInputFiles(paths[index])
  await page.getByLabel("Back Side",{exact:true}).setInputFiles(paths[2])
  await page.getByText("Start Verification").click()
  await expect(page.locator(".conclusion h2")).toHaveText(index?"Verified against local original":"Tampered document",{timeout:110000})
 }
 await upload(0)
 const id=new URL(page.url()).hash.slice(1)
 await expect(page.locator(".annotation").first()).toBeVisible()
 await expect(page.locator(".discard-panel")).toBeVisible()
 await expect(page.locator(".discard-item").first()).toBeVisible()
 await expect(page.locator(".aadhaar-fields thead")).toContainText("Local original")
 for(const label of ["Contours","Ref boxes","Diff (black)","Otsu mask"]){
  await page.getByRole("button",{name:label,exact:true}).click()
 }
 await page.getByRole("button",{name:"Boxes",exact:true}).click()
 await page.getByText("Compare close-up").click()
 await expect(page.locator(".close-up svg")).toHaveCount(2)
 await expect(page.locator(".portrait-matrix-row")).toHaveCount(3)
 await expect(page.locator(".portrait-compare img")).toHaveCount(3)
 await expect(page.locator(".portrait-compare")).toContainText("60 × 60")
 await page.getByRole("button",{name:"Flagged",exact:true}).click()
 await expect(page.getByRole("row").filter({hasText:id})).toContainText("Tampered")
 await page.goto("/#"+id)
 await page.getByText("Retry with reupload").click()
 await upload(1)
 await page.getByRole("button",{name:"History",exact:true}).click()
 await expect(page.getByRole("row").filter({hasText:id})).toContainText("Completed")
 for(const view of ["pending","flagged"]){
  const response=await page.request.get("/api/cases?view="+view+"&q="+id)
  expect(await response.json()).toEqual([])
 }
})
