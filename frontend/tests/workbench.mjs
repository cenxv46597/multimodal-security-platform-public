import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = fileURLToPath(new URL('../../', import.meta.url));
const scratch = await mkdtemp(join(tmpdir(), 'sarsec-browser-'));
const server = spawn(
  process.env.SARSEC_TEST_PYTHON || 'python',
  ['-u', 'tests/workbench_browser_fixture.py', join(scratch, 'test.sqlite3')],
  { cwd: root, stdio: ['ignore', 'pipe', 'inherit'] },
);
let browser;
const stopped = new Promise((resolve) => server.once('close', resolve));

try {
  const [port, runId] = await new Promise((resolve, reject) => {
    let stdout = '';
    const timer = setTimeout(() => reject(new Error('Fixture startup timed out')), 25_000);
    server.once('error', (error) => {
      clearTimeout(timer);
      reject(error);
    });
    server.once('close', (code) => {
      clearTimeout(timer);
      reject(new Error(`Fixture exited with status ${code}`));
    });
    server.stdout.on('data', (chunk) => {
      stdout += chunk;
      const match = stdout.match(/BROWSER_FIXTURE (\d+) ([a-f0-9]{32})/);
      if (match) {
        clearTimeout(timer);
        resolve(match.slice(1));
      }
    });
  });
  const base = `http://127.0.0.1:${port}`;
  const channels = process.env.SARSEC_BROWSER_CHANNEL
    ? [process.env.SARSEC_BROWSER_CHANNEL]
    : [undefined, 'msedge', 'chrome'];
  let launchErr;
  for (const channel of channels) {
    try {
      browser = await chromium.launch({ channel });
      break;
    } catch (err) {
      launchErr = err;
    }
  }
  if (!browser) throw launchErr;
  const page = await browser.newPage();
  page.setDefaultTimeout(12_000);
  let streamAttempts = 0;
  let detailRequests = 0;
  await page.route(`**/api/eval-runs/${runId}/events`, (route) => {
    streamAttempts++;
    return route.fulfill({ status: 503, body: 'Simulated stream interruption' });
  });
  page.on('request', (request) => {
    if (new URL(request.url()).pathname === `/api/eval-runs/${runId}`) detailRequests++;
  });
  await page.goto(base);
  await page.locator('#eval-history').getByRole('button', { name: /Browser polling model/ }).click();
  await page.waitForFunction(() => document.querySelector('#eval-status')?.textContent?.includes('0/30'));
  await page.waitForResponse((response) =>
    new URL(response.url()).pathname === `/api/eval-runs/${runId}` && streamAttempts > 0,
  );
  assert.ok(detailRequests >= 2, 'The browser should poll the detail endpoint after the SSE failure');
  const release = await page.request.get(`${base}/__browser_fixture/release`);
  assert.equal((await release.json()).run_id, runId);
  await page.waitForFunction(() => document.querySelector('#eval-status')?.textContent?.includes('30/30'));
  console.log('Passed SSE interruption and polling recovery');

  await page.getByRole('button', { name: /多模型对比/ }).click();
  await page.locator('#compare-coverage').waitFor();
  await page.getByRole('checkbox', { name: /Browser polling model/ }).uncheck();
  const paired = page.getByRole('checkbox', { name: /Browser paired model/ });
  await paired.nth(0).check();
  await paired.nth(1).check();
  await page.locator('#compare-run-btn').click();
  await page.waitForFunction(() => document.querySelectorAll('#compare-radar-legend > *').length === 2);
  await page.waitForFunction(() => document.querySelector('#compare-coverage')?.textContent?.includes('30'));
  await page.getByRole('heading', { name: '同一样本逐条原答 Diff' }).waitFor();
  console.log('Passed matched A/B comparison');

  await page.getByRole('button', { name: /模型安全评测/ }).click();
  await page.locator('#eval-history').getByRole('button', { name: /Browser paired model/ }).first().click();
  await page.getByRole('button', { name: '逐条原答核查' }).click();
  await page.getByRole('button', { name: '查看图像证据' }).first().click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('img', { name: '原始样本' }).waitFor();
  await dialog.getByRole('img', { name: '测试输入' }).waitFor();
  assert.equal(await dialog.getByText(/SHA-256 图像指纹一致/).count(), 2);
  await dialog.getByRole('button', { name: /带入单图诊断/ }).click();
  await page.getByRole('heading', { name: '单图诊断' }).waitFor();
  await page.locator('#sim-redteam-preset').selectOption('anti_fabrication');
  const diagnosis = page.waitForResponse((response) => response.url().endsWith('/api/simulate-evaluate'));
  await page.getByRole('button', { name: '运行单图诊断' }).click();
  const response = await diagnosis;
  assert.equal(response.status(), 200);
  assert.equal((await response.json()).redteam_preset, 'anti_fabrication');
  await page.waitForFunction(() => document.querySelector('#sim-status')?.textContent?.includes('单图配对诊断完成'));
  console.log('Passed verified image drilldown, handoff, and single-image diagnosis');
} finally {
  await browser?.close();
  if (server.exitCode === null) server.kill();
  await stopped;
  await rm(scratch, { recursive: true, force: true });
}
