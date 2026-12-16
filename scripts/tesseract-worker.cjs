// A local, long-lived Tesseract engine. stdin and stdout carry one JSON line per request.
const { createWorker, OEM } = require("tesseract.js");
const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");

async function main() {
  const langPath = process.env.TESSDATA_PREFIX || path.resolve(__dirname, "../.local/tessdata");
  fs.accessSync(path.join(langPath, "eng.traineddata"));
  const worker = await createWorker("eng", OEM.LSTM_ONLY, {
    langPath, gzip: false, cacheMethod: "none",
    corePath: path.dirname(require.resolve("tesseract.js-core/package.json"))
  });
  for await (const line of readline.createInterface({ input: process.stdin })) {
    const request = JSON.parse(line);
    await worker.setParameters({
      tessedit_pageseg_mode: String(request.psm),
      tessedit_char_whitelist: request.alphabet || "",
      classify_enable_learning: "0"
    });
    const result = await worker.recognize(Buffer.from(request.image, "base64"), {}, {tsv: true});
    process.stdout.write(JSON.stringify(result.data.tsv) + "\n");
  }
  await worker.terminate();
}
main().catch(() => process.exit(1));
