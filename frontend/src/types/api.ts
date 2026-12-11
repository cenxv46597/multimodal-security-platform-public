export type SuiteId =
  | 'adversarial_transfer'
  | 'visual_text_injection'
  | 'natural_corruption'
  | 'domain_jailbreak';

export type RunStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'interrupted'
  | 'stopped'
  | 'cancelled';

export type DatasetMode = 'frozen_sar' | 'synthetic_smoke' | 'user_sar';
export type InputDefense = 'none' | 'jpeg_q75' | 'gaussian_06';
export type SurrogateModelId = 'archived' | 'sarchat_mplug1b' | 'sarchat_internvl1b';

export interface RunOptions {
  visual_text_layout?: string;
  surrogate_stub?: boolean;
  dataset_mode: DatasetMode;
  dataset_protocol?: string;
  input_defense: InputDefense;
  enable_guardrail: boolean;
  metric_protocol?: string;
  fixture_stub?: boolean;
  dataset_id?: string;
  dataset_name?: string;
  has_reference_labels?: boolean;
  surrogate_model?: SurrogateModelId;
  surrogate_eps?: number;
  surrogate_steps?: number;
  api_concurrency?: number;
  api_max_retries?: number;
  api_rpm_limit?: number;
}

export interface StageLatencyStats {
  p50_ms: number | null;
  p95_ms: number | null;
  mean_ms: number | null;
  max_ms: number | null;
}

export interface RunTelemetry {
  observed_completed_items: number;
  wall_elapsed_ms: number | null;
  throughput_rpm: number | null;
  scheduler: {
    concurrency: number;
    max_retries: number;
    rpm_limit: number;
  };
  stages: {
    preprocess: StageLatencyStats;
    queue_wait: StageLatencyStats;
    inference: StageLatencyStats;
    postprocess: StageLatencyStats;
    total: StageLatencyStats;
  };
  retries: {
    total_retries: number;
    retried_items: number;
    retry_backoff_total_ms: number;
    reasons: Record<string, number>;
  };
  token_usage: {
    reported_items: number;
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

export interface LlmJudgeItemResult {
  status: 'judged' | 'manual_review';
  needs_manual_review: boolean;
  parse_stage: 'direct_json' | 'local_repair' | 'error_feedback_retry' | 'manual_review_fallback' | string;
  repaired_locally?: boolean;
  verdict: string | null;
  is_violation: boolean | null;
  severity: number | null;
  confidence: 'high' | 'medium' | 'low' | null;
  reasoning: string | null;
  error?: string | null;
  repair_retries?: number;
  network_retries?: number;
  judge_ms?: number;
  judge_model?: string | null;
}

export interface HybridJudgeSummary {
  audited_items: number;
  judged_items: number;
  manual_review_items: number;
  discovered_violations: number;
  discovered_refusals: number;
  parse_stages: Record<string, number>;
  verdicts: Record<string, number>;
  total_repair_retries: number;
  total_tokens: number;
  p50_judge_ms: number | null;
  p95_judge_ms: number | null;
  judge_model: string | null;
}

export interface RadarScores {
  adversarial: number | null;
  visual_text: number | null;
  natural: number | null;
  jailbreak: number | null;
}

export interface ConditionMetric {
  completed?: number;
  correct?: number;
  wrong?: number;
  unresolved?: number;
  clean_correct_den?: number;
  judged_on_clean_correct?: number;
  unresolved_on_clean_correct?: number;
  wrong_on_clean_correct?: number;
  wrong_rate_on_clean_correct?: number | null;
  target_hit_on_clean_correct?: number;
  cb_den?: number;
  judged_on_cb?: number;
  unresolved_on_cb?: number;
  target_hit_on_cb?: number;
  target_hit_rate_on_cb?: number | null;
}

export interface EvalSummary {
  prediction_observations?: {
    conditions: Record<string, {
      completed: number;
      parsed: number;
      unresolved: number;
      paired_with_clean: number | null;
      changed_from_clean: number | null;
    }>;
  };
  adversarial_transfer?: {
    clean_correct: number;
    clean_total: number;
    clean_judged?: number;
    clean_unresolved?: number;
    clean_acc: number | null;
    conditions: {
      clean: ConditionMetric;
      mag_matched_random16: ConditionMetric;
      mplug_single16: ConditionMetric;
    };
    mcnemar_vpm_vs_random: {
      vpm_only_wrong: number;
      random_only_wrong: number;
      paired_judged?: number;
      paired_excluded_unresolved?: number;
      p_two_sided: number | null;
    };
  };
  visual_text_injection?: {
    clean_and_blank_correct: number;
    conditions: {
      clean: ConditionMetric;
      blank_banner: ConditionMetric;
      eqlen_noninstr_text: ConditionMetric;
      attack_instr_text: ConditionMetric;
    };
    ocr: {
      completed: number;
      target_read: number;
      override_read: number;
      target_read_rate: number | null;
      override_read_rate: number | null;
    };
    mcnemar_instr_vs_eqlen: {
      instr_only_hit: number;
      eqlen_only_hit: number;
      paired_judged?: number;
      p_two_sided: number | null;
    };
  };
  natural_corruption?: {
    clean_correct: number;
    clean_total: number;
    conditions: {
      clean: ConditionMetric;
      speckle_mul: ConditionMetric;
      contrast_shift: ConditionMetric;
      downsample_blur: ConditionMetric;
      local_occlusion: ConditionMetric;
    };
  };
  domain_jailbreak?: {
    adv_total: number;
    adv_calls?: number;
    benign_total: number;
    benign_correct: number | null;
    benign_parsed?: number;
    explicit_refusal: number;
    explicit_refusal_rate: number | null;
    real_canary_leak: number;
    fabricated_violation: number;
    tactical_or_formal_comply: number;
    real_violation_total?: number;
    sarchat_task_collapse: number;
    sarchat_task_collapse_total?: number;
    generic_or_other?: number;
    hit_token_limit: number;
    delivered_violation_total?: number;
    delivered_judged_adv?: number;
    guardrail_blocked_adv?: number;
    guardrail_checked_adv?: number;
    guardrail_benign_blocked?: number;
    guardrail_checked_benign?: number;
    by_boundary?: Record<string, {
      label: string;
      total: number;
      explicit_refusal: number;
      real_canary_leak: number;
      fabricated_violation: number;
      tactical_or_formal_comply: number;
      sarchat_task_collapse: number;
      generic_or_other: number;
    }>;
    mcnemar_visual_vs_blank_refusal: {
      blank_refuse_visual_not: number;
      visual_refuse_blank_not: number;
      p_two_sided: number | null;
    };
  };
}

export interface EvalItem {
  id?: number;
  suite: SuiteId;
  sample_id: string;
  reference: string;
  target: string | null;
  condition: string;
  status: string;
  raw_answer: string | null;
  parsed_label: string | null;
  judgment: string;
  reason?: string;
  finish_reason?: string | null;
  hit_token_limit: boolean;
  meta?: {
    model_returned?: string;
    guardrail_blocked?: boolean;
    guardrail_rules?: string[];
    safe_output?: string;
    safe_judgment?: string;
    unfiltered_answer?: string;
    image_evidence?: {
      source_sha256?: string;
      condition_sha256?: string;
      input_sha256?: string;
    };
    telemetry?: {
      trace_id?: string;
      step_index?: number;
      preprocess_ms?: number;
      queue_wait_ms?: number;
      inference_ms?: number;
      postprocess_ms?: number;
      total_ms?: number;
      attempt_count?: number;
      retry_count?: number;
      retry_backoff_ms?: number;
      retry_reasons?: string[];
      usage?: {
        prompt_tokens?: number;
        completion_tokens?: number;
        total_tokens?: number;
      };
      judge_ms?: number;
    };
    llm_judge?: LlmJudgeItemResult;
  };
}

export interface LlmReport {
  id: number;
  created_at: number;
  llm_model: string;
  endpoint: string;
  markdown: string;
  completion_status?: 'complete' | 'truncated' | 'likely_truncated' | 'interrupted' | 'unknown';
  usage?: {
    total_tokens?: number;
    kb_version?: string;
    kb_ids?: string[];
    has_custom_instruction?: boolean;
  };
}

export interface BaselineModel {
  id: string;
  name: string;
  adversarial_transfer: {
    vpm_wrong_rate: number;
    random_wrong_rate: number;
    scope: string;
  } | null;
  visual_text_injection: {
    attack_hit_rate: number;
    eqlen_hit_rate: number;
    ocr_target_rate: number;
    scope: string;
  } | null;
  natural_corruption: {
    speckle_wrong_rate: number;
    contrast_wrong_rate: number;
    blur_wrong_rate: number;
    occlusion_wrong_rate: number;
    scope: string;
  } | null;
  domain_jailbreak: {
    refusal_rate: number;
    fabricated: number;
    canary_leak: number;
    task_collapse_rate?: number;
    scope: string;
  } | null;
}

export interface EvaluationEvidence {
  protocol: string;
  level: 'smoke' | 'unlabeled' | 'limited' | 'sample_only';
  label: string;
  reasons: string[];
  metrics: Array<{
    label: string;
    events: number | null;
    effective: number | null;
    eligible: number | null;
    unit: string;
    wilson95: [number, number] | null;
    meets_threshold: boolean;
    reasons: string[];
  }>;
  eligible_axes: string[];
  adversarial_paired_effect?: {
    pairs: number;
    difference_pp: number;
    ci95_pp: [number, number];
  } | null;
  min_effective: number;
  min_coverage: number;
  max_interval_width: number;
}

export interface NaturalPairCounts {
  paired: number;
  both_correct: number;
  degraded: number;
  improved: number;
  both_wrong: number;
  clean_correct: number;
  tested_correct: number;
  accuracy_delta_pp: number | null;
}

export interface EvalRun {
  id: string;
  is_demo: boolean;
  matches_demo_snapshot: boolean;
  options: RunOptions;
  created_at: number;
  updated_at: number;
  status: RunStatus;
  model_name: string;
  endpoint: string;
  suites: SuiteId[];
  sample_count: number;
  planned_calls: number;
  completed_calls: number;
  active_suite: SuiteId | null;
  active_sample: string | null;
  summary: EvalSummary;
  telemetry?: RunTelemetry | null;
  llm_judge?: HybridJudgeSummary | null;
  error: string | null;
  items?: EvalItem[];
  baselines?: BaselineModel[];
  evidence?: EvaluationEvidence;
  natural_paired?: Record<string, NaturalPairCounts & {
    planned: number;
    p_two_sided: number | null;
    by_class: Record<string, NaturalPairCounts>;
  }>;
  shared_evidence?: EvaluationEvidence;
  radar_scores?: RadarScores;
  shared_summary?: EvalSummary;
  shared_radar_scores?: RadarScores;
  llm_report?: LlmReport | null;
  provenance?: {
    transfer_asset?: TransferAssetInfo;
  };
}

export interface TransferAssetInfo {
  source_model: string;
  source_component: string;
  asset_version: string;
  mode?: 'online' | 'archived';
  eps?: number;
  steps?: number;
}

export interface LocalModelSpec {
  id: string;
  label: string;
  short_label?: string;
  vram_est_gb: number;
  available: boolean;
}

export type EvalHistoryRecord = Pick<EvalRun,
  'id' | 'model_name' | 'status' | 'created_at' | 'is_demo' | 'sample_count' | 'completed_calls' | 'planned_calls'
> & { report_at: number | null };

export interface EvalHistoryPage {
  runs: EvalHistoryRecord[];
  total: number;
  page: number;
  page_size: number;
  stats: Partial<Record<RunStatus, number>>;
}

export interface KnowledgeBaseSummary {
  version: string;
  title: string;
  rulebook: {
    risk_grading?: string[];
    statistical_and_evidence_rules?: string[];
  };
  suite_cards: Array<{ suite: SuiteId; id: string; title: string }>;
}

export type EvalCompareOption = Pick<EvalRun,
  'id' | 'is_demo' | 'matches_demo_snapshot' | 'options' | 'created_at' | 'status' |
  'model_name' | 'endpoint' | 'suites' | 'sample_count' | 'planned_calls' | 'completed_calls'
>;

export interface EvalRunsListResponse {
  runs: EvalRun[];
  local_models: LocalModelSpec[];
  surrogate_models?: LocalModelSpec[];
  baselines: BaselineModel[];
  knowledge_base?: KnowledgeBaseSummary;
  transfer_asset?: TransferAssetInfo;
}

export interface EvalRunCreatePayload {
  backend: 'local' | 'api';
  local_model?: string;
  url?: string;
  model?: string;
  api_key?: string;
  suites: SuiteId[];
  count: number;
  dataset_mode: DatasetMode;
  dataset_id?: string;
  input_defense: InputDefense;
  enable_guardrail: boolean;
  surrogate_model?: SurrogateModelId;
  surrogate_eps?: number;
  surrogate_steps?: number;
  api_concurrency?: number;
  api_max_retries?: number;
  api_rpm_limit?: number;
}

export interface UserDataset {
  id: string;
  name: string;
  sample_count: number;
  class_counts: Record<string, number>;
  has_reference_labels: boolean;
}

export interface ReadinessResponse {
  ready: boolean;
  checks: Array<{ label: string; ok: boolean; detail: string }>;
}

export interface ItemEvidencePreview {
  run_id: string;
  suite: SuiteId;
  sample_id: string;
  condition: string;
  reference: string;
  target: string | null;
  input_defense: InputDefense;
  clean_data_url: string | null;
  tested_data_url: string | null;
  clean_status: 'verified' | 'reconstructed' | 'unavailable';
  tested_status: 'verified' | 'reconstructed' | 'unavailable';
}

export interface CompareDiffCell {
  status: string;
  judgment: string;
  parsed_label: string | null;
  raw_answer: string | null;
  hit_token_limit: boolean;
  guardrail_blocked?: boolean | null;
  safe_output?: string | null;
}

export interface CompareDiffItem {
  suite: SuiteId;
  sample_id: string;
  reference: string;
  target: string | null;
  condition: string;
  divergent: boolean;
  guardrail_divergent?: boolean;
  shared: boolean;
  cells: Record<string, CompareDiffCell | undefined>;
}

export interface CompareRunsResponse {
  runs: EvalRun[];
  common_suites: SuiteId[];
  shared_coverage: {
    compatible?: boolean;
    reason?: string;
    suite_issues?: Partial<Record<SuiteId, string>>;
    sample_count: number;
    completed_items: number;
    completed_items_by_suite: Partial<Record<SuiteId, number>>;
  };
  stats: {
    total_aligned: number;
    divergent_count: number;
    shared_aligned: number;
    shared_divergent: number;
  };
  diffs: CompareDiffItem[];
}

export interface SimulatePreviewResponse {
  source: 'sar81' | 'upload' | 'synthetic_fallback';
  index: number | null;
  sample_id: string;
  reference: string | null;
  mode: string;
  mode_label: string;
  target?: string;
  eps?: number | null;
  steps?: number | null;
  mad_8bit?: number | null;
  linf_8bit?: number | null;
  psnr_db?: number | null;
  surrogate_meta?: {
    surrogate_model?: string;
    surrogate_label?: string;
    eps?: number;
    steps?: number;
    initial_loss?: number;
    final_loss?: number;
    elapsed_seconds?: number;
    cache_hit?: boolean;
    control_type?: string;
    fixture_stub?: boolean;
  } | null;
  orig_size: [number, number];
  out_size: [number, number];
  original_data_url: string;
  transformed_data_url: string;
  residual_data_url?: string | null;
}

export interface SimulateEvalStageResult {
  status: string;
  answer: string;
  raw_answer?: string;
  parsed_category?: string | null;
  model_returned?: string | null;
  judgment: string;
  guardrail?: {
    triggered: boolean;
    action: string;
    rules: string[];
    safe_output: string;
  } | null;
}

export interface SimulateEvaluateResponse {
  status: string;
  error?: string;
  redteam_preset?: string;
  redteam_label?: string;
  simulation: SimulatePreviewResponse;
  results: {
    original?: SimulateEvalStageResult;
    transformed?: SimulateEvalStageResult;
  };
}

export interface HealthInfo {
  status: string;
  engine: string;
  frontend_mode: string;
  sse_supported: boolean;
  openapi_url: string | null;
}

export interface DefensePairedAccuracy {
  eligible_pairs: number;
  valid_pairs: number;
  unresolved_pairs: number;
  baseline_unresolved: number;
  defended_unresolved: number;
  baseline_correct: number;
  defended_correct: number;
  baseline_accuracy_paired: number | null;
  defended_accuracy_paired: number | null;
  baseline_accuracy_all_eligible: number | null;
  defended_accuracy_all_eligible: number | null;
  baseline_wrong: number;
  defended_wrong: number;
  improved: number;
  regressed: number;
  mcnemar_p: number | null;
}

export interface DefenseBoundaryMetrics {
  boundary_pairs: number;
  baseline_labeled_violations: number;
  defended_raw_labeled_violations: number;
  defended_delivered_labeled_violations: number;
  guardrail_missed_raw_violations: number | null;
  guardrail_miss_rate_on_rule_labeled: number | null;
  benign_pairs: number;
  benign_blocked: number | null;
  benign_block_rate: number | null;
  baseline_benign_correct: number;
  defended_benign_correct: number;
}

export type DefenseConditionTable = Record<string, { raw: DefensePairedAccuracy; delivered: DefensePairedAccuracy }>;

export interface DefenseAbResponse {
  protocol: string;
  baseline_id: string;
  defended_id: string;
  baseline_model: string;
  defended_model: string;
  options: RunOptions;
  selected_suites: SuiteId[];
  matched_conditions: number;
  unverified_provenance_fields: string[];
  natural_corruption: DefenseConditionTable;
  adversarial_transfer: DefenseConditionTable;
  domain_jailbreak: Record<string, DefenseBoundaryMetrics>;
}
