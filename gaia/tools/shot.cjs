// Screenshot a local HTML page at given widths, optionally clicking selectors first.
// usage: node tools/shot.cjs page.html outprefix [width,...] [click1;click2]
const { chromium } = require(process.env.HOME + "/dev/mandarin-practice/node_modules/playwright");
(async () => {
  const [page, out, widths = "1280,720,390", clicks = ""] = process.argv.slice(2);
  const b = await chromium.launch();
  for (const w of widths.split(",").map(Number)) {
    const p = await b.newPage({ viewport: { width: w, height: 900 }, deviceScaleFactor: 1 });
    const errs = [];
    p.on("pageerror", e => errs.push(e.message)); p.on("console", m => m.type() === "error" && errs.push(m.text()));
    await p.goto("file://" + require("path").resolve(page)); await p.waitForTimeout(800);
    for (const c of clicks.split(";").filter(Boolean)) { await p.click(c); await p.waitForTimeout(1500); }
    await p.screenshot({ path: `${out}-${w}.png`, fullPage: w !== 1280 ? false : true });
    console.log(w, "errors:", errs.length ? errs : "none");
    await p.close();
  }
  await b.close();
})();
