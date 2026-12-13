                                                                                      

export type Modality = "text" | "image" | "video" | "crossmodal";
export type JobStatus = "queued" | "processing" | "completed" | "completed_with_limitations" | "failed";

export interface ModelInfo {
  id: string;
  name: string;
  version: string;
  framework: string;
  details: Record<string, unknown>;
}

export interface ProgressInfo {
  stage: string;
  percent: number;
  message: string;
  updated_at?: string | null;
  stages?: Record<string, StageInfo> | null;
}

export type StageStatus = "pending" | "running" | "done" | "failed" | "skipped" | "unavailable";

export interface StageInfo {
  label: string;
  status: StageStatus;
  percent: number;
  message: string;
}

export interface ErrorInfo {
  code: string;
  message: string;
  details?: unknown;
}

export interface AnalysisSummary {
  analysis_id: string;
  modality: Modality;
  status: JobStatus;
  created_at: string;
  completed_at?: string | null;
  title?: string | null;
  verdict?: string | null;
  headline?: string | null;
  model_id?: string | null;
  model_version?: string | null;
  batch_id?: string | null;
  summary_counts?: Record<string, number> | null;
}

export interface AnalysisRecord<R = Record<string, any>> extends AnalysisSummary {
  started_at?: string | null;
  model?: ModelInfo | null;
  input: Record<string, any>;
  progress?: ProgressInfo | null;
  result?: R | null;
  warnings: string[];
  limitations: string[];
  error?: ErrorInfo | null;
  report_formats: string[];
}

export interface JobAccepted {
  job_id: string;
  analysis_id: string;
  modality: Modality;
  status: JobStatus;
  status_url: string;
  result_url: string;
}

export interface JobStatusResponse {
  job_id: string;
  analysis_id: string;
  modality: Modality;
  status: JobStatus;
  progress?: ProgressInfo | null;
  error?: ErrorInfo | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  record?: AnalysisRecord | null;
}

export interface HistoryPage {
  items: AnalysisSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface StatsResponse {
  total: number;
  by_modality: Record<Modality, number>;
  by_status: Record<string, number>;
  verdicts: Record<Modality, Record<string, number>>;
  recent: AnalysisSummary[];
  daily: { date: string; text: number; image: number; video: number; crossmodal?: number }[];
}

export interface EngineStatus {
  modality: Modality | "vision";
  provider?: string | null;
  model?: string | null;
  state: "ready" | "not_loaded" | "loading" | "missing_checkpoint" | "not_configured" | "dependency_missing" | "error";
  available: boolean;
  loaded: boolean;
  message: string;
  model_id: string;
  name: string;
  framework: string;
  checkpoint_path?: string | null;
  checkpoint_exists?: boolean;
  run_config_source?: string | null;
  run_config_warnings?: string[];
  required_files?: string[];
  env_vars?: string[];
  configuration?: Record<string, string>;
  recorded_metrics?: RecordedMetrics;
  experimental_general_mode?: string;
  details?: Record<string, any>;
  load_seconds?: number | null;
}

export interface RecordedMetrics {
  in_domain: Record<string, any>;
  validation: Record<string, any>;
  cross_dataset: Record<string, any>;
}

export interface ModelsStatus {
  text: EngineStatus;
  image: EngineStatus;
  video: EngineStatus;
  vision?: EngineStatus;
  inference: { max_concurrent: number; active: number; active_jobs: number };
}

export interface PublicConfig {
  max_image_upload_mb: number;
  max_video_upload_mb: number;
  max_text_chars: number;
  min_text_chars: number;
  image_extensions: string[];
  video_extensions: string[];
  retention_days: number;
  keep_original_uploads: boolean;
}

export interface BatchAccepted {
  batch_id: string;
  items: { analysis_id: string; modality: Modality; title?: string | null; status: JobStatus }[];
  rejected: { item: string; error: ErrorInfo }[];
}

export interface BatchSummary {
  batch_id: string;
  created_at?: string | null;
  complete: boolean;
  items: AnalysisSummary[];
  findings: string[];
  note: string;
}

                                                                           
export interface ImageResult {
  label: "REAL" | "FAKE";
  fake_probability: number;
  real_probability: number;
  confidence: number;
  logit: number;
  threshold: number;
  decision_rule: string;
  images: { original: string; model_input: string; gradcam_overlay?: string; gradcam_heatmap?: string };
  preprocessing: Record<string, string>;
  gradcam: { available: boolean; target_layer: string; target: string; colormap: string; overlay_alpha: number; explanation: string };
  original_upload_url?: string;
}

                                                                           
export interface VideoFrame {
  clip: number;
  position: number;
  frame_index: number;
  time_seconds: number;
  p_fake: number;
  attention: number;
  segment: number;
  image_url: string;
}

export interface VideoClip {
  clip_index: number;
  role: string;
  frame_indices: number[];
  frame_times: number[];
  frame_probabilities: number[];
  attention_weights: number[];
  video_logit: number;
  scores: Record<string, number>;
  fallback_flag: number;
  fallback: string;
  degenerate: boolean;
  frames: VideoFrame[];
}

export interface VideoResult {
  label: "REAL" | "MANIPULATED";
  suspicion_score: number;
  threshold: number;
  threshold_note: string;
  decision_rule: string;
  scorer: string;
  scorer_description: string;
  temperature: number;
  near_threshold: boolean;
  margin: number;
  clips_evaluated: number;
  frames_per_clip: number;
  frames_analysed: number;
  unique_frames_decoded: number;
  tta_flip: boolean;
  per_clip_scores: number[];
  all_scorers_per_clip: Record<string, number[]>;
  primary_clip: {
    clip_index: number;
    sampled_frame_indices: number[];
    frame_probabilities: number[];
    attention_weights: number[];
    uniform_attention: number;
  };
  most_suspicious_frames: {
    rank: number;
    position: number;
    frame_index: number;
    time_seconds: number;
    p_fake: number;
    attention: number;
    image_url: string;
    gradcam_url?: string;
  }[];
  clips: VideoClip[];
  degenerate_clip: boolean;
  video: { fps: number; num_frames: number; width: number; height: number; duration: number; codec?: string | null };
  face: { crop_used: boolean; found: boolean | null; box: number[] | null; detector: string | null; context_preview_url?: string | null; crop_scale?: number };
  explainability: {
    temporal_attention: string;
    frame_probabilities: string;
    gradcam: { available: boolean; layer: string | null; target: string; error: string | null; explanation: string };
  };
  run_config: Record<string, any>;
  timings_seconds: Record<string, number>;
  original_upload_url?: string;
}

                                                                          
export type Verdict =
  | "SUPPORTED"
  | "MOSTLY_SUPPORTED"
  | "PARTIALLY_TRUE"
  | "MISLEADING"
  | "CONTRADICTED"
  | "OUTDATED"
  | "DISPUTED"
  | "UNVERIFIABLE"
  | "OPINION_PREDICTION";

export interface ExtractedClaim {
  claim_id: string;
  original_text: string;
  normalized_claim: string;
  claim_type: "factual" | "opinion" | "prediction" | "speculation";
  category: string;
  entities: string[];
  dates: string[];
  numbers: string[];
  regions: string[];
  attribution: string | null;
  qualifiers: string[];
  context: string;
}

export interface EvidenceItem {
  evidence_id: string;
  claim_id: string;
  source_id: string;
  source_title: string;
  publisher: string;
  url: string;
  domain: string;
  publication_date: string | null;
  retrieval_date: string;
  source_category: string;
  effective_category: string;
  excerpt: string;
  evidence_relationship: "supports" | "contradicts" | "provides_context" | "neutral_or_inconclusive";
  relevance: string;
  directness: string;
  evidence_type: string;
  relevance_explanation: string;
  confirms: string | null;
  contradicts: string | null;
  missing_context: string | null;
  discrepancies: string[];
  content_status: "full_text" | "snippet_only";
  independence_group: string;
  injection_suspected: boolean;
}

export interface ClaimVerification {
  claim_id: string;
  verdict: Verdict;
  confidence_score: number | null;
  confidence_level: "High" | "Moderate" | "Low" | null;
  confidence_explanation: string;
  short_explanation: string;
  supporting_evidence_ids: string[];
  contradicting_evidence_ids: string[];
  context_evidence_ids: string[];
  missing_information: string[];
  final_reasoning: string;
  why_not_other_verdicts: string;
  timeline_notes: string | null;
  independent_source_count: number;
  policy_notes: string[];
  generated_by: "llm" | "system";
}

export interface ClaimAnalysis {
  claim: ExtractedClaim;
  status: "verified" | "not_applicable" | "error";
  queries: { query: string; purpose: string; rationale: string }[];
  source_ids: string[];
  evidence: EvidenceItem[];
  verification: ClaimVerification | null;
  limitations: string[];
  error: string | null;
}

export interface SourceRecord {
  source_id: string;
  url: string;
  title: string;
  publisher: string;
  domain: string;
  publication_date: string | null;
  retrieval_date: string;
  source_category: string;
  content_status: "full_text" | "snippet_only";
  extraction_error: string | null;
  found_for_claims: string[];
  injection_suspected: boolean;
}

export interface TextResult {
  status: "completed" | "completed_with_limitations" | "failed";
  pipeline_status: string;
  failed_stage: string | null;
  errors: string[];
  input_warnings: string[];
  article_text: string;
  article_summary: string;
  claims: ExtractedClaim[];
  claim_analyses: ClaimAnalysis[];
  sources: SourceRecord[];
  overall: {
    headline: string;
    summary: string;
    key_findings: string[];
    reader_guidance: string;
    verdict_profile: string;
    generated_by: "llm" | "system";
  } | null;
  limitations: string[];
  metadata: Record<string, any>;
  verdict_counts: Record<Verdict, number>;
  verdict_labels: Record<Verdict, string>;
  verdict_colors: Record<Verdict, string>;
  source_category_labels: Record<string, string>;
  claims_total: number;
  factual_claims: number;
  confidence_note: string;
}

                                                                                                   
export type ArticleFactualityVerdict = "TRUE" | "MOSTLY_TRUE" | "MIXED" | "MOSTLY_FALSE" | "FALSE" | "UNVERIFIABLE";
export type ImageAuthenticityVerdict = "LIKELY_REAL" | "LIKELY_MANIPULATED" | "INCONCLUSIVE";
export type RelationshipVerdict = "MATCH" | "PARTIAL_MATCH" | "MISMATCH" | "INSUFFICIENT_EVIDENCE" | "AMBIGUOUS";
export type ImageClaimRelation = "SUPPORTS" | "PARTIALLY_SUPPORTS" | "CONTRADICTS" | "NOT_SHOWN" | "CANNOT_DETERMINE";

export interface CrossEvidence {
  evidence_id: string;
  source_id: string;
  source_title: string;
  publisher: string;
  url: string;
  publication_date: string | null;
  excerpt: string;
  evidence_relationship: string;
}

export interface ArticleClaim {
  claim_id: string;
  text: string;
  original_text: string;
  claim_type: string;
  category: string;
  status: string | null;
  verdict: Verdict | null;
  confidence_score: number | null;
  confidence_level: string | null;
  explanation: string | null;
  final_reasoning: string | null;
  supporting_evidence: CrossEvidence[];
  contradicting_evidence: CrossEvidence[];
  sources: { source_id: string; title: string; url: string; publisher: string; publication_date: string | null }[];
}

export interface VisualElement {
  element_id: string;
  category: string;
  description: string;
  location_in_image: string;
  certainty: string;
}

export interface ClaimImageComparison {
  claim_id: string;
  claim_text: string;
  claim_type: string;
  text_verdict: Verdict | null;
  visually_assessable: boolean;
  relation: ImageClaimRelation;
  relation_label: string;
  model_relation: ImageClaimRelation;
  visual_evidence_ids: string[];
  visual_evidence: string;
  visual_elements: { element_id: string; description: string; certainty: string }[];
  unestablished_aspects: string[];
  explanation: string;
  policy_notes: string[];
}

export interface ImageDescription {
  summary: string;
  image_type: string;
  main_subjects: string[];
  objects: string[];
  activities: string[];
  scene: string;
  setting: string;
  people_description: string;
  visible_text: { text: string; context: string; legibility: string }[];
  identified_entities: { name: string; entity_type: string; basis: string; certainty: string }[];
  visible_dates_or_times: string[];
  location_clues: string[];
  cannot_establish: string[];
  quality_notes: string;
}

export interface CrossModalResult {
  analysis_id: string;
  analysis_timestamp: string;
  article_factuality: {
    verdict: ArticleFactualityVerdict;
    label: string;
    score: number | null;
    coverage: number;
    explanation: string;
    factual_claims: number;
    assessed_claims: number;
    unchecked_claims: string[];
    verdict_counts: Partial<Record<Verdict, number>>;
    claim_contributions: { claim_id: string; verdict: Verdict; signal: number; confidence: number | null; independent_groups: number; weight: number }[];
    notes?: string[];
  };
  article_claims: ArticleClaim[];
  image_authenticity: {
    verdict: ImageAuthenticityVerdict;
    label: string;
    classifier_label: "REAL" | "FAKE";
    fake_probability: number;
    confidence: number;
    threshold: number;
    inconclusive_band: [number, number];
    explanation: string;
    images: { original: string; model_input?: string; gradcam_overlay?: string; gradcam_heatmap?: string };
    gradcam: Record<string, any>;
  };
  fake_probability: number;
  image_description: ImageDescription | null;
  extracted_visual_elements: VisualElement[];
  claim_image_comparisons: ClaimImageComparison[];
  relationship_verdict: RelationshipVerdict | null;
  relationship: {
    verdict: RelationshipVerdict | null;
    status: string;
    label: string;
    reason?: string | null;
    explanation: string;
    meaning?: string;
    decision_rule?: string;
    article_subject?: string;
    topic_relation?: string;
    topic_relation_confidence?: string;
    topic_relation_explanation?: string;
    depicts_reported_event?: string;
    contradicting_elements?: { element_id: string; description?: string | null; explanation: string }[];
    alternative_interpretations?: string[];
    model_suggested_verdict?: RelationshipVerdict;
    policy_notes?: string[];
    relation_counts?: Partial<Record<ImageClaimRelation, number>>;
    visually_assessable_claims?: number;
    provenance_caveat?: string;
  };
  final_assessment: {
    headline: string;
    summary: string;
    article: string;
    image: string;
    relationship: string;
    flags: string[];
    cautions: string[];
    verdicts: Record<string, string | null>;
  };
  limitations: string[];
  visual_understanding: { status: string; provider: string | null; model: string | null; reason: string | null };
  stages: Record<string, StageInfo>;
}
