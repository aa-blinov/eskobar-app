/**
 * Regenerate the README screenshots and the social-sharing image.
 *
 * Prereqs: node + playwright (npm i playwright && npx playwright install chromium),
 * the static server on :8778 (python -m http.server 8778 --directory web)
 * and the app server on :8777 (python server.py 8777).
 *
 * Usage: node scripts/shots.mjs [outDir]   (default outDir: docs/screenshots)
 * The OG image always goes to web/og-image.png (deployed to the Pages root).
 * Run it from a directory where playwright is installed; set ESCOBAR_ROOT
 * to the repo path if the script is invoked from elsewhere.
 */
import { chromium } from 'playwright';
import path from 'path';
import { fileURLToPath } from 'url';

const ROOT = process.env.ESCOBAR_ROOT
  || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT = process.argv[2] || path.join(ROOT, 'docs', 'screenshots');
const STATIC = 'http://127.0.0.1:8778/';
const SERVER = 'http://127.0.0.1:8777/';

const browser = await chromium.launch();

async function shot(url, file, {
  locale = 'ru-RU', colorScheme = 'light', viewport = { width: 1280, height: 900 },
  verdict = true, fullPage = true, outDir = OUT, model = 'tiny',
} = {}) {
  const ctx = await browser.newContext({ locale, colorScheme, viewport });
  // tiny model keeps the ONNX download small; the UI defaults to lite.
  await ctx.addInitScript((m) => localStorage.setItem('eskobar-model', m), model);
  const page = await ctx.newPage();
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  if (verdict) {
    await page.waitForSelector('#verdict', { state: 'visible', timeout: 300000 });
    await page.waitForTimeout(1500); // let the bar animations finish
  } else {
    await page.waitForTimeout(2000);
  }
  await page.screenshot({ path: path.join(outDir, file), fullPage });
  await ctx.close();
  console.log('saved', file);
}

// Hero: browser build, Russian, light, with verdict.
await shot(STATIC + '?demo=1', 'browser-demo.png');
// Initial state (no verdict), model + head switches visible.
await shot(STATIC, 'browser-initial.png', { verdict: false });
// English locale (auto-detected from navigator.language).
await shot(STATIC + '?demo=1', 'browser-demo-en.png', { locale: 'en-US' });
// Dark theme (follows the OS color scheme in auto mode).
await shot(STATIC + '?demo=1', 'browser-demo-dark.png', { colorScheme: 'dark' });
// Phone viewport (responsive layout).
await shot(STATIC + '?demo=1', 'browser-demo-phone.png', { viewport: { width: 390, height: 844 } });
// Server build (server.py, BGE backend) with results.
await shot(SERVER + '?demo=1', 'server-ui.png');
// Social-sharing image (OG), 1200x630, deployed to the Pages root.
// Scroll back to the top so the header and controls are in frame.
{
  const ctx = await browser.newContext({ locale: 'ru-RU', viewport: { width: 1200, height: 630 } });
  await ctx.addInitScript(() => localStorage.setItem('eskobar-model', 'tiny'));
  const page = await ctx.newPage();
  await page.goto(STATIC + '?demo=1', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#verdict', { state: 'visible', timeout: 300000 });
  await page.waitForTimeout(1500);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(ROOT, 'web', 'og-image.png') });
  await ctx.close();
  console.log('saved og-image.png');
}

await browser.close();
console.log('all done');
