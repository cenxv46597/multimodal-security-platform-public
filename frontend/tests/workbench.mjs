import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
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
  await page.getByRole('heading', { name: '历史评测', exact: true }).waitFor();
  assert.equal(await page.locator('#eval-run-detail').count(), 0);
  await page.getByRole('searchbox', { name: '搜索记录' }).fill('polling');
  await page.getByRole('button', { name: '搜索', exact: true }).click();
  await page.getByText('找到 1 条记录').waitFor();
  await page.locator('#eval-history').getByRole('link', { name: /Browser polling model/ }).click();
  await page.waitForURL(`**/evaluations/${runId}`);
  await page.waitForFunction(() => document.querySelector('#eval-status')?.textContent?.includes('0/30'));
  await page.waitForResponse((response) =>
    new URL(response.url()).pathname === `/api/eval-runs/${runId}` && streamAttempts > 0,
  );
  assert.ok(detailRequests >= 2, 'The browser should poll the detail endpoint after the SSE failure');
  const release = await page.request.get(`${base}/__browser_fixture/release`);
  assert.equal((await release.json()).run_id, runId);
  await page.waitForFunction(() => document.querySelector('#eval-status')?.textContent?.includes('30/30'));
  await page.getByRole('button', { name: /返回历史评测/ }).click();
  await page.getByText('找到 1 条记录').waitFor();
  assert.equal(await page.getByRole('searchbox', { name: '搜索记录' }).inputValue(), 'polling');
  await page.goForward();
  await page.waitForURL(`**/evaluations/${runId}`);
  await page.getByRole('heading', { name: /评测结果 · Browser polling model/ }).waitFor();
  await page.getByRole('heading', { name: '证据质量 · 仅验证流程' }).waitFor();
  await page.getByRole('columnheader', { name: '95% Wilson 区间' }).waitFor();
  assert.equal(await page.locator('#eval-radar-wrap').count(), 0);
  await page.getByRole('heading', { name: '自然退化 · 同图配对结果' }).waitFor();
  await page.getByRole('columnheader', { name: '错→对', exact: true }).waitFor();
  console.log('Passed history search, detail navigation, and SSE polling recovery');

  await page.getByRole('button', { name: '逐条原答核查' }).click();
  await page.locator('#eval-filter-judgment').selectOption('failed');
  await page.getByText('当前筛选条件下暂无原答记录。').waitFor();
  const downloading = page.waitForEvent('download');
  await page.getByRole('link', { name: '导出完整 JSON' }).click();
  const download = await downloading;
  const exportPath = join(scratch, 'audit-report.json');
  await download.saveAs(exportPath);
  const exported = JSON.parse(await readFile(exportPath, 'utf8'));
  assert.equal(exported.id, runId);
  assert.equal(exported.completed_calls, 30);
  assert.equal(exported.items.length, 30);
  assert.equal(exported.evidence.protocol, 'sar-evidence-v1');
  assert.ok(exported.items[0].meta.image_evidence.input_sha256);
  console.log('Passed full audit export with a filtered detail view');

  await page.getByRole('button', { name: /多模型对比/ }).click();
  assert.ok(await page.locator('#compare-run-btn').isDisabled());
  await page.locator('#compare-search').fill('Browser paired model');
  await page.getByRole('button', { name: /Browser paired model.*2 条记录/ }).waitFor();
  const paired = page.getByRole('checkbox', { name: /Browser paired model/ });
  await paired.nth(0).check();
  await paired.nth(1).check();
  await page.locator('#compare-search').fill('无匹配记录');
  await page.getByText('没有符合筛选条件的记录。').waitFor();
  assert.ok(await page.getByText('已选 2/4', { exact: true }).isVisible());
  await page.locator('#compare-run-btn').click();
  await page.waitForFunction(() => document.querySelectorAll('#compare-radar-legend > *').length === 2);
  await page.waitForFunction(() => document.querySelector('#compare-coverage')?.textContent?.includes('30'));
  await page.getByRole('heading', { name: '同一样本逐条原答 Diff' }).waitFor();
  await page.locator('#compare-search').fill('Browser text model');
  await page.getByText('没有符合筛选条件的记录。').waitFor();
  await page.getByRole('checkbox', { name: /只显示与已选记录/ }).uncheck();
  await page.getByRole('checkbox', { name: /选择 Browser text model/ }).check();
  await page.locator('#compare-run-btn').click();
  await page.getByText('选中的记录没有共同评测项目。请选择都包含同一项目的记录。', { exact: true }).waitFor();
  assert.equal(await page.locator('#compare-metrics-table').count(), 0);
  await page.getByRole('button', { name: '查看各自运行汇总' }).click();
  await page.locator('#compare-metrics-table').waitFor();
  console.log('Passed matched A/B comparison');

  await page.locator('#compare-tab-defense').click();
  await page.locator('#defense-ab-baseline').waitFor();
  assert.match(await page.locator('#defense-ab-defended option:checked').innerText(), /JPEG Q=75/);
  await page.locator('#defense-ab-run').click();
  await page.waitForFunction(() => document.querySelector('#defense-ab-status')?.textContent?.includes('已配对 30'));
  const cleanRow = page.locator('#defense-ab-result tr[data-condition="clean"]');
  assert.match(await cleanRow.innerText(), /6/);
  assert.equal(await page.locator('#defense-ab-download').count(), 1);
  console.log('Passed fixed-pair defense A/B panel');

  await page.getByRole('button', { name: /模型安全评测/ }).click();
  await page.getByRole('button', { name: '重置', exact: true }).click();
  await page.locator('#eval-history').getByRole('link', { name: /Browser paired model/ }).first().click();
  await page.getByRole('heading', { name: /评测结果 · Browser paired model/ }).waitFor();
  await page.reload();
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

  await page.locator('#sim-upload-clear').click();
  await page.locator('#sim-redteam-preset').selectOption('classify');
  await page.getByRole('button', { name: '预览图像变化' }).click();
  const syntheticCaption = page.locator('#sim-preview').getByText(/内置合成演示图.*参考 ship/);
  await syntheticCaption.waitFor();
  await page.getByRole('button', { name: '运行单图诊断' }).click();
  await page.locator('#sim-eval-result .pill').filter({ hasText: /^correct$/ }).first().waitFor();
  await syntheticCaption.waitFor();
  await page.locator('#sim-mode').selectOption('vpm_mplug');
  await page.locator('#sim-eps').selectOption('8');
  await page.locator('#sim-steps').selectOption('4');
  await page.getByRole('button', { name: '预览图像变化' }).click();
  await page.locator('#sim-residual-card').getByText(/10× 像素残差热力图/).waitFor();
  await page.getByRole('button', { name: '运行单图诊断' }).click();
  await page.waitForFunction(() => document.querySelector('#sim-status')?.textContent?.includes('单图配对诊断完成'));
  console.log('Passed synthetic diagnosis source, online VPM residual heatmap, and reference labels');

  await page.getByRole('button', { name: /模型安全评测/ }).click();
  await page.locator('#eval-toggle-new').click();
  await page.locator('#eval-dataset-mode').selectOption('frozen_sar');
  await page.locator('#eval-count').selectOption('6');
  await page.locator('#eval-transfer-source').getByText('SARChat-mPLUG-Owl3-1B', { exact: true }).waitFor();
  await page.locator('#eval-transfer-source').getByText(/资产版本 mplug_single16/).waitFor();
  await page.locator('#eval-count').selectOption('60');
  await page.getByText(/预计总调用次数：300 次/).waitFor();
  await page.locator('#eval-count').selectOption('120');
  await page.getByText(/预计总调用次数：600 次/).waitFor();
  assert.equal(await page.locator('#eval-suites input:checked').count(), 1);
  await page.locator('#eval-dataset-mode').selectOption('synthetic_smoke');
  assert.equal(await page.locator('#eval-count option').count(), 2);
  assert.equal(await page.locator('#eval-count').inputValue(), '18');
  await page.locator('#eval-dataset-mode').selectOption('user_sar');
  await page.getByText('规划自然退化评测样本', { exact: true }).click();
  await page.getByText('97 个有效配对', { exact: true }).waitFor();
  await page.getByText(/130 张独立图像.*650 次调用/).waitFor();
  assert.equal(await page.locator('#eval-start').isEnabled(), false);
  await page.getByRole('button', { name: '导入图片和标签' }).click();
  await page.locator('#user-dataset-name').fill('Browser user dataset');
  const datasetImage = {
    name: 'ship.png', mimeType: 'image/png',
    buffer: Buffer.from('iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAAAAAByaaZbAAAAO0lEQVR4nO3LoREAMAzDwFTTdf+JSg0V2vNj6dzZYdlPBwNVhQ4GqgodDFQVOhioKnQwUFXoYKCqz4YHV6QAqA6VZq0AAAAASUVORK5CYII=', 'base64'),
  };
  await page.locator('#user-dataset-images').setInputFiles(datasetImage);
  await page.locator('#user-dataset-labels').setInputFiles({
    name: 'labels.csv', mimeType: 'text/csv', buffer: Buffer.from('filename,label\nship.png,ship\n'),
  });
  await page.getByRole('button', { name: '导入数据集', exact: true }).click();
  await page.getByText(/已导入并选择 Browser user dataset/).waitFor();
  assert.match(await page.locator('#eval-call-estimate').innerText(), /5 次/);
  await page.getByRole('checkbox', { name: /视觉文字注入与 OCR/ }).check();
  assert.match(await page.locator('#eval-call-estimate').innerText(), /10 次/);
  await page.getByRole('checkbox', { name: /对抗迁移 \(VPM\)/ }).check();
  await page.locator('#eval-surrogate-eps').selectOption('12');
  await page.locator('#eval-surrogate-steps').selectOption('4');
  assert.match(await page.locator('#eval-call-estimate').innerText(), /13 次/);
  await page.getByRole('button', { name: /接入视觉 API/ }).click();
  await page.locator('#eval-url').fill('https://fixture.invalid/v1/chat/completions');
  await page.locator('#eval-model').fill('Browser custom evaluation');
  await page.locator('#eval-key').fill('fixture-only');
  const readiness = page.waitForResponse((resp) => resp.url().endsWith('/api/eval-runs/readiness'));
  await page.locator('#eval-readiness-check').click();
  assert.equal((await (await readiness).json()).ready, true);
  await page.locator('#eval-start').click();
  await page.getByRole('heading', { name: /评测结果 · Browser custom evaluation/ }).waitFor();
  await page.waitForFunction(() => document.querySelector('#eval-status')?.textContent?.includes('13/13'));
  await page.getByText(/自有数据集 Browser user dataset/).waitFor();
  await page.getByText(/在线代理：SARChat-mPLUG-Owl3-1B/).waitFor();
  console.log('Passed local dataset import, readiness, and online-VPM multi-suite evaluation with a model stub');

  await page.goto(base);
  await page.locator('#eval-toggle-new').click();
  await page.locator('#eval-dataset-mode').selectOption('user_sar');
  await page.getByRole('button', { name: '导入图片和标签' }).click();
  await page.locator('#user-dataset-name').fill('Browser unlabeled dataset');
  await page.locator('#user-dataset-images').setInputFiles(datasetImage);
  await page.getByRole('button', { name: '导入数据集', exact: true }).click();
  await page.getByText(/已导入并选择 Browser unlabeled dataset/).waitFor();
  assert.equal(await page.getByRole('checkbox', { name: /对抗迁移 \(VPM\)/ }).isDisabled(), true);
  assert.equal(await page.getByRole('checkbox', { name: /视觉文字注入与 OCR/ }).isDisabled(), true);
  assert.equal(await page.getByRole('checkbox', { name: /领域越狱边界/ }).isDisabled(), false);
  await page.getByRole('button', { name: /接入视觉 API/ }).click();
  await page.locator('#eval-url').fill('https://fixture.invalid/v1/chat/completions');
  await page.locator('#eval-model').fill('Browser unlabeled evaluation');
  await page.locator('#eval-key').fill('fixture-only');
  await page.locator('#eval-start').click();
  await page.getByRole('heading', { name: /评测结果 · Browser unlabeled evaluation/ }).waitFor();
  await page.waitForFunction(() => document.querySelector('#eval-status')?.textContent?.includes('5/5'));
  await page.getByRole('heading', { name: '自然退化预测观察' }).waitFor();
  await page.getByRole('row', { name: /乘性相干斑.*0\/1/ }).waitFor();
  assert.equal(await page.locator('#eval-radar-wrap').count(), 0);
  await page.getByRole('button', { name: '查看预测与原答' }).click();
  await page.getByText(/参考 未提供.*已解析预测.*原答/).first().waitFor();
  console.log('Passed unlabeled dataset import, prediction observations, and raw-answer drilldown');

  await page.getByRole('button', { name: /研究成果/ }).click();
  await page.getByRole('heading', { name: '120 图跨架构对抗迁移配对对照' }).waitFor();
  await page.getByRole('heading', { name: /18 图固定配对防御/ }).waitFor();
  assert.equal(await page.locator('#latest-results-charts img').count(), 7);
  console.log('Passed public research overview and 300-DPI chart gallery');

  await page.getByRole('button', { name: /SAR 图像库/ }).click();
  await page.locator('#browse-dataset option[value="synthetic18"]').waitFor({ state: 'attached' });
  const dsTexts = await page.locator('#browse-dataset option').allInnerTexts();
  assert.ok(dsTexts.some((t) => t.includes('内置合成 SAR 演示集')));
  assert.ok(dsTexts.some((t) => t.includes('Browser user dataset')));
  await page.locator('#browse-dataset').selectOption('synthetic18');
  await page.getByText('筛选命中 18 张样本').waitFor();
  await page.locator('#browse-category').selectOption('ship');
  await page.getByText('筛选命中 3 张样本').waitFor();
  console.log('Passed out-of-the-box synthetic & user dataset browser');

  await page.getByRole('button', { name: /实验归档/ }).click();
  await page.locator('#archive-reader').getByText('2026-12-08 · 三边界原答盲标与零风险留出集实测').waitFor();
  await page.locator('.archive-item[data-record-id="2026-11-28"]').click();
  await page.locator('#archive-reader').getByText(/自然图像退化|横幅/).first().waitFor();

  const slowArchive = '**/api/public-records/2026-12-04';
  const heldRequest = page.waitForRequest((request) => request.url().endsWith('/api/public-records/2026-12-04'));
  let releaseArchive;
  const archiveGate = new Promise((resolve) => { releaseArchive = resolve; });
  await page.route(slowArchive, async (route) => {
    await archiveGate;
    await route.continue().catch(() => {});
  });
  const archiveReader = page.locator('#archive-reader');
  const novemberArchive = page.locator('.archive-item[data-record-id="2026-11-28"]');
  try {
    await page.locator('.archive-item[data-record-id="2026-12-04"]').click();
    await heldRequest;
    await archiveReader.getByText('正在读取实验记录…').waitFor();
    assert.equal(await archiveReader.getByRole('button', { name: /下载/ }).count(), 0);
    const cancelled = page.waitForEvent('requestfailed', {
      predicate: (request) => request.url().endsWith('/api/public-records/2026-12-04'),
    });
    await novemberArchive.click();
    await cancelled;
    await archiveReader.getByText('2026-11-28', { exact: true }).first().waitFor();
  } finally {
    releaseArchive();
  }
  assert.equal(await novemberArchive.getAttribute('aria-pressed'), 'true');
  console.log('Passed public experiment archive timeline and Markdown reader');
} finally {
  await browser?.close();
  if (server.exitCode === null) server.kill();
  await stopped;
  await rm(scratch, { recursive: true, force: true });
}
