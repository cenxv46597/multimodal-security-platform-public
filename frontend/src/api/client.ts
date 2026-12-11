import type {
  CompareRunsResponse,
  DefenseAbResponse,
  EvalCompareOption,
  EvalHistoryPage,
  EvalRun,
  EvalRunCreatePayload,
  EvalRunsListResponse,
  HealthInfo,
  HybridJudgeSummary,
  ItemEvidencePreview,
  LlmReport,
  ReadinessResponse,
  SimulateEvaluateResponse,
  SimulatePreviewResponse,
  UserDataset,
} from '../types/api';

async function parseJsonOrThrow<T>(resp: Response, fallbackMsg: string): Promise<T> {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error((data && typeof data.error === 'string' && data.error) || fallbackMsg);
  }
  return data as T;
}

export async function getHealth(): Promise<HealthInfo> {
  const resp = await fetch('/api/health');
  return parseJsonOrThrow<HealthInfo>(resp, '无法读取后端引擎状态');
}

export async function fetchEvalRuns(limit = 30): Promise<EvalRunsListResponse> {
  const resp = await fetch(`/api/eval-runs?limit=${limit}`);
  return parseJsonOrThrow<EvalRunsListResponse>(resp, '读取评测记录失败');
}

export async function fetchEvalCompareOptions(): Promise<EvalCompareOption[]> {
  const resp = await fetch('/api/eval-runs/compare-options');
  return (await parseJsonOrThrow<{ runs: EvalCompareOption[] }>(resp, '读取可对比记录失败')).runs;
}

export async function fetchEvalHistory(params: URLSearchParams, signal: AbortSignal): Promise<EvalHistoryPage> {
  const resp = await fetch(`/api/eval-runs/history?${params}`, { signal });
  return parseJsonOrThrow<EvalHistoryPage>(resp, '读取评测历史失败');
}

export async function fetchUserDatasets(signal: AbortSignal): Promise<UserDataset[]> {
  const resp = await fetch('/api/user-datasets', { signal });
  return (await parseJsonOrThrow<{ datasets: UserDataset[] }>(resp, '读取自有数据集失败')).datasets;
}

export async function importUserDataset(body: string, signal: AbortSignal): Promise<UserDataset> {
  const resp = await fetch('/api/user-datasets', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal,
  });
  return (await parseJsonOrThrow<{ dataset: UserDataset }>(resp, '导入自有数据集失败')).dataset;
}

export async function deleteUserDataset(datasetId: string): Promise<void> {
  const resp = await fetch(`/api/user-datasets/${encodeURIComponent(datasetId)}`, {
    method: 'DELETE',
  });
  await parseJsonOrThrow(resp, '删除自有数据集失败');
}

export async function fetchEvalRunDetail(
  runId: string,
  suite = '',
  judgment = '',
  signal?: AbortSignal,
): Promise<EvalRun> {
  const qs = new URLSearchParams();
  if (suite) qs.set('suite', suite);
  if (judgment) qs.set('judgment', judgment);
  const suffix = qs.toString() ? `?${qs}` : '';
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}${suffix}`, { signal });
  const data = await parseJsonOrThrow<{ run: EvalRun }>(resp, '读取评测详情失败');
  return data.run;
}

export async function checkEvalReadiness(
  payload: EvalRunCreatePayload,
  signal?: AbortSignal,
): Promise<ReadinessResponse> {
  const resp = await fetch('/api/eval-runs/readiness', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  return parseJsonOrThrow<ReadinessResponse>(resp, '无法完成就绪检查');
}

export async function createEvalRun(payload: EvalRunCreatePayload): Promise<string> {
  const resp = await fetch('/api/eval-runs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonOrThrow<{ id: string }>(resp, '启动评测任务失败');
  return data.id;
}

export async function cancelEvalRun(runId: string): Promise<void> {
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}/cancel`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}',
  });
  await parseJsonOrThrow(resp, '取消评测失败');
}

export async function deleteEvalRun(runId: string): Promise<void> {
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}/delete`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}',
  });
  await parseJsonOrThrow(resp, '删除评测记录失败');
}

export async function auditRunWithLlmJudge(
  runId: string,
  payload: {
    url: string;
    model: string;
    api_key: string;
    concurrency?: number;
    max_repair_retries?: number;
    force_reaudit?: boolean;
  },
): Promise<{ audited_now: number; llm_judge: HybridJudgeSummary | null; run: EvalRun }> {
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}/llm-judge`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(resp, 'AI 裁判复核执行失败');
}

export async function resumeEvalRun(
  runId: string,
  payload: {
    url?: string;
    api_key?: string;
    api_concurrency?: number;
    api_max_retries?: number;
    api_rpm_limit?: number;
  },
): Promise<void> {
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}/resume`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  await parseJsonOrThrow(resp, '断点续跑启动失败');
}

export async function fetchItemEvidence(
  runId: string,
  suite: string,
  sampleId: string,
  condition: string,
  signal?: AbortSignal,
): Promise<ItemEvidencePreview> {
  const qs = new URLSearchParams({ suite, sample_id: sampleId, condition });
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}/item-preview?${qs}`, { signal });
  return parseJsonOrThrow<ItemEvidencePreview>(resp, '无法读取图像证据');
}

export async function compareEvalRuns(
  ids: string[],
  suite = '',
  onlyDivergent = false,
  signal?: AbortSignal,
): Promise<CompareRunsResponse> {
  const qs = new URLSearchParams({
    ids: ids.join(','),
    suite,
    only_divergent: onlyDivergent ? '1' : '0',
  });
  const resp = await fetch(`/api/eval-runs/compare?${qs}`, { signal });
  return parseJsonOrThrow<CompareRunsResponse>(resp, '多模型对比请求失败');
}

export async function fetchDefenseAb(
  baselineId: string,
  defendedId: string,
  signal?: AbortSignal,
): Promise<DefenseAbResponse> {
  const qs = new URLSearchParams({ baseline: baselineId, defended: defendedId });
  const resp = await fetch(`/api/eval-runs/defense-ab?${qs}`, { signal });
  return parseJsonOrThrow<DefenseAbResponse>(resp, '固定配对防护对照请求失败');
}

export interface StreamLlmReportParams {
  runId: string;
  url: string;
  model: string;
  api_key: string;
  use_kb: boolean;
  custom_instruction: string;
  onDelta: (chunk: string) => void;
  signal?: AbortSignal;
}

export async function streamLlmReport(params: StreamLlmReportParams): Promise<LlmReport> {
  const resp = await fetch(`/api/eval-runs/${encodeURIComponent(params.runId)}/llm-report/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      url: params.url,
      model: params.model,
      api_key: params.api_key,
      use_kb: params.use_kb,
      custom_instruction: params.custom_instruction,
    }),
    signal: params.signal,
  });

  const ctype = (resp.headers.get('Content-Type') || '').toLowerCase();
  if (!resp.ok || !ctype.includes('text/event-stream') || !resp.body) {
    // Fallback to synchronous endpoint if running against legacy HTTP server
    if (resp.status === 404 || resp.status === 400) {
      const syncResp = await fetch(`/api/eval-runs/${encodeURIComponent(params.runId)}/llm-report`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: params.url,
          model: params.model,
          api_key: params.api_key,
          use_kb: params.use_kb,
          custom_instruction: params.custom_instruction,
        }),
        signal: params.signal,
      });
      const syncData = await parseJsonOrThrow<{ report: LlmReport }>(syncResp, '生成报告失败');
      params.onDelta(syncData.report.markdown);
      return syncData.report;
    }
    await parseJsonOrThrow(resp, '流式生成报告请求失败');
    throw new Error('流式响应不可用');
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finalReport: LlmReport | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sepIdx: number;
    while ((sepIdx = buffer.indexOf('\n\n')) !== -1) {
      const rawBlock = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + 2);
      let eventType = 'message';
      let dataStr = '';
      for (const line of rawBlock.split('\n')) {
        if (line.startsWith('event:')) eventType = line.slice(6).trim();
        else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      const parsed = JSON.parse(dataStr);
      if (eventType === 'delta' && typeof parsed.text === 'string') {
        params.onDelta(parsed.text);
      } else if (eventType === 'done' && parsed.report) {
        finalReport = parsed.report as LlmReport;
      } else if (eventType === 'error') {
        throw new Error(parsed.error || '流式报告生成失败');
      }
    }
  }

  if (!finalReport) {
    throw new Error('流式报告连接提前结束');
  }
  return finalReport;
}

export async function previewSimulation(payload: {
  index: number;
  mode: string;
  target: string;
  custom_text: string;
  eps?: number;
  steps?: number;
  image_data_url?: string | null;
  image_name?: string;
}): Promise<SimulatePreviewResponse> {
  if (payload.image_data_url) {
    const resp = await fetch('/api/simulate-transform', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return parseJsonOrThrow<SimulatePreviewResponse>(resp, '图像变换生成失败');
  }
  const qs = new URLSearchParams({
    index: String(payload.index),
    mode: payload.mode,
    target: payload.target,
    custom_text: payload.custom_text,
    ...(payload.eps !== undefined ? { eps: String(payload.eps) } : {}),
    ...(payload.steps !== undefined ? { steps: String(payload.steps) } : {}),
  });
  const resp = await fetch(`/api/simulate-transform?${qs}`);
  return parseJsonOrThrow<SimulatePreviewResponse>(resp, '图像变换生成失败');
}

export async function runSingleDiagnosis(payload: Record<string, unknown>): Promise<SimulateEvaluateResponse> {
  const resp = await fetch('/api/simulate-evaluate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<SimulateEvaluateResponse>(resp, '单图诊断推理失败');
}
