// Optional browser check for the built site. Run after build_docs.py.
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

const site = pathToFileURL(path.join(__dirname, "dist") + path.sep);
const widths = [320, 390, 505, 760, 850, 851, 956, 1120, 1430];

async function check() {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(new URL("flow.html#equation", site).href);
    await page.locator(".stages #equation").waitFor();
    const nodes = page.locator(".flow .map .node");
    assert.equal(await nodes.count(), 9);
    for (const width of widths) {
      await page.setViewportSize({width, height: 800});
      for (const node of await nodes.all()) {
        await node.click();
        const hash = await node.getAttribute("href");
        const step = page.locator(".stages > section" + hash);
        await step.waitFor();
        const layout = await step.evaluate(section => {
          const heading = section.querySelector("h2");
          const bar = document.querySelector(".step-bar");
          return {
            width: section.clientWidth,
            available: bar.clientWidth,
            lines: heading.clientHeight / parseFloat(getComputedStyle(heading).lineHeight),
            overflow: section.scrollWidth - section.clientWidth
          };
        });
        const label = width + "px " + hash + " " + JSON.stringify(layout);
        // A collapsed panel can wrap every letter without overflowing the page.
        assert.ok(layout.width >= layout.available - 1 && layout.available > 0, label);
        assert.ok(layout.lines <= 3.1 && layout.overflow <= 1, label);
      }
      const repeat = await page.locator(".map .return span").boundingBox();
      const map = await page.locator(".flow .map").boundingBox();
      assert.ok(repeat.x + repeat.width <= map.x + map.width + 1, width + "px loop label");
    }

    await page.goto(new URL("builder.html", site).href);
    for (const width of widths) {
      await page.setViewportSize({width, height: 800});
      const editor = page.locator(".expression #equation");
      assert.ok((await editor.boundingBox()).width > 150, width + "px equation editor");
      assert.ok(await page.locator("#formula").evaluate(el =>
        el.querySelector("math") && el.scrollWidth <= el.clientWidth + 1
      ), width + "px notebook formula");
    }
    assert.deepEqual(errors, []);
    console.log("Walkthrough and equation editor verified at", widths.length, "widths");
  } finally {
    await browser.close();
  }
}

check().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
