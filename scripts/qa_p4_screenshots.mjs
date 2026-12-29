import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const url = process.env.QA_URL || 'http://127.0.0.1:4173';
const outDir = path.resolve('artifacts/p4_ui_modules_integration/screenshots');
fs.mkdirSync(outDir, { recursive: true });

async function measureMaxRafMs(page, durationMs = 1200) {
  return page.evaluate((ms) => new Promise((resolve) => {
    const start = performance.now();
    let last = start;
    let maxGap = 0;
    let frames = 0;
    function tick(now) {
      const gap = now - last;
      if (frames > 0 && gap > maxGap) maxGap = gap;
      last = now;
      frames++;
      if (now - start >= ms) {
        resolve({ frames, maxGapMs: Math.round(maxGap * 10) / 10 });
        return;
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }), durationMs);
}

async function runViewport(browser, label, viewport, isMobile) {
  const ctx = await browser.newContext({ viewport, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  const consoleErrors = [];
  const pageErrors = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => pageErrors.push(String(err)));

  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(outDir, `${label}_welcome_${viewport.width}x${viewport.height}.png`) });

  // Open sample portrait / Studio workspace
  const sampleBtn = page.getByRole('button', { name: /Try sample|Sample|ตัวอย่าง/i }).first();
  if (await sampleBtn.count()) {
    await sampleBtn.click();
  } else {
    // Fallback: click any button with "sample" text
    const fallback = page.locator('button', { hasText: /sample|ตัวอย่าง/i }).first();
    if (await fallback.count()) await fallback.click();
  }
  await page.waitForTimeout(2200);
  const rafPlaster = await measureMaxRafMs(page, 1000);
  await page.screenshot({ path: path.join(outDir, `${label}_studio_plaster_${viewport.width}x${viewport.height}.png`) });

  let rafTrueSkin = null;
  if (!isMobile) {
    // Open View popover and switch surface finish to True Skin
    const viewBtn = page.getByRole('button', { name: /^View$|^มุมมอง$/i }).first();
    if (await viewBtn.count()) {
      await viewBtn.click();
      await page.waitForTimeout(350);
    }
    const trueSkinBtn = page.getByRole('button', { name: /True Skin|ผิวจริง/i }).first();
    if (await trueSkinBtn.count()) {
      await trueSkinBtn.click();
      await page.waitForTimeout(1000);
      rafTrueSkin = await measureMaxRafMs(page, 800);
      await page.screenshot({ path: path.join(outDir, `${label}_studio_trueskin_${viewport.width}x${viewport.height}.png`) });
      // Close View popover if still open
      if (await viewBtn.count()) {
        await viewBtn.click();
        await page.waitForTimeout(250);
      }
    }
    // Open Export tab
    const exportTab = page.getByRole('tab', { name: /Export|ส่งออก/i }).first();
    const exportBtn = (await exportTab.count()) ? exportTab : page.getByRole('button', { name: /^Export$|^ส่งออก$/i }).first();
    if (await exportBtn.count()) {
      await exportBtn.click();
      await page.waitForTimeout(600);
      await page.screenshot({ path: path.join(outDir, `${label}_studio_export_${viewport.width}x${viewport.height}.png`) });
    }
  }

  await ctx.close();
  return {
    label,
    viewport,
    consoleErrors,
    pageErrors,
    rafPlaster,
    rafTrueSkin,
  };
}

const t0 = Date.now();
const candidates = [
  path.join(process.env.LOCALAPPDATA || '', 'ms-playwright', 'chromium_headless_shell-1259', 'chrome-headless-shell-win64', 'chrome-headless-shell.exe'),
  path.join(process.env.LOCALAPPDATA || '', 'ms-playwright', 'chromium-1259', 'chrome-win64', 'chrome.exe'),
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
];
const executablePath = candidates.find((p) => p && fs.existsSync(p));
const browser = await chromium.launch({
  headless: true,
  ...(executablePath ? { executablePath } : {}),
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
try {
  const desktop = await runViewport(browser, 'desktop', { width: 1440, height: 900 }, false);
  const mobile = await runViewport(browser, 'mobile', { width: 390, height: 844 }, true);
  const summary = {
    url,
    outDir,
    elapsedMs: Date.now() - t0,
    desktop,
    mobile,
    screenshots: fs.readdirSync(outDir).filter((f) => f.endsWith('.png')).sort(),
  };
  console.log(JSON.stringify(summary, null, 2));
  fs.writeFileSync(path.join(outDir, 'qa_summary.json'), JSON.stringify(summary, null, 2));
} finally {
  await browser.close();
}
