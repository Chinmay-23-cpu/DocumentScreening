import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import {test,expect} from "@playwright/test";

// Keep personal images and text out of traces, screenshots and test reports.
test.use({trace:"off",screenshot:"off",video:"off"});
test.skip(!existsSync("ssim_dataset/manifest.csv"),"Private demo library unavailable");
test("dataset OCR and portraits are paired independently from the judge SSIM replay",async({page})=>{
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
  await expect(page.getByRole("region",{name:"Verification result"})).toBeVisible({timeout:110000})
 }
 await upload(0)
 await expect(page.locator(".aadhaar-fields thead")).toContainText("Printed text (OCR)")
 await expect(page.locator(".aadhaar-fields thead")).toContainText("Decoded QR")
 await expect(page.locator(".portrait-compare img")).toHaveCount(2)
 await expect(page.locator(".portrait-compare")).toContainText("60 × 60")
 await expect(page.getByLabel("Judge SSIM comparison")).toHaveCount(0)
 await page.getByRole("button",{name:"Judge SSIM",exact:true}).click()
 const evidence = page.getByLabel("Judge SSIM comparison")
 await expect(evidence.locator(".annotation").first()).toBeVisible()
 await evidence.getByText("Compare close-up").click()
 await expect(evidence.locator(".close-up svg")).toHaveCount(2)
 await page.getByText("Retry with reupload").click()
 await upload(1)
 await page.getByRole("button",{name:"Judge SSIM",exact:true}).click()
 await expect(evidence).toContainText("Every decoded pixel matches the enrolled original.")
 await expect(page.locator(".conclusion h2")).not.toHaveText("Verified against local original")

})

test("mixed dataset sides have a separate judge pairing result", async ({page}) => {
 const python=process.platform==="win32"?".venv/Scripts/python.exe":".venv/bin/python"
 const [front,back]=JSON.parse(execFileSync(python,["-c",`
import csv, json
with open("ssim_dataset/manifest.csv", encoding="utf-8-sig") as manifest:
    rows = list(csv.DictReader(manifest))
front = next(row for row in rows if row["document"] == "aadhaar_front")
back = next(row for row in rows if row["document"] == "aadhaar_back" and row["reference_person"] != front["reference_person"])
print(json.dumps([front["reference_path"], back["reference_path"]]))
`],{encoding:"utf8"})).map((p:string)=>path.resolve("ssim_dataset",p))
 await page.goto("/#signin")
 await page.getByLabel("Password",{exact:true}).fill(process.env.FOLIO_BROWSER_PASSWORD!)
 await page.getByRole("button",{name:"Sign in",exact:true}).click()
 await page.getByLabel("Front Side",{exact:true}).setInputFiles(front)
 await page.getByLabel("Back Side",{exact:true}).setInputFiles(back)
 await page.getByRole("button",{name:"Start Verification",exact:true}).click()
 await expect(page.getByRole("region",{name:"Verification result"})).toBeVisible({timeout:110000})
 await expect(page.locator(".conclusion")).not.toContainText("Front and back match different enrolled documents.")
 await page.getByRole("button",{name:/SSIM Structural Analysis/}).click()
 await expect(page.getByRole("group",{name:"SSIM replay layers"})).toBeVisible()
 await expect(page.getByLabel("Judge SSIM comparison")).toContainText("Front and back match different enrolled documents.")
 await page.getByRole("button",{name:"SSIM map",exact:true}).click()
 await expect(page.getByLabel("Image layer")).toHaveValue("similarity")
 const href=await page.getByRole("link",{name:"Report",exact:true}).getAttribute("href")
 const report=await page.request.get(href!)
 expect((await report.text()).includes("Front and back match different enrolled documents.")).toBe(true)
})
