export type DatasetLicencePolicy = "allow_sharealike" | "permissive_only";
export type LexicalRegister = "neutral" | "formal" | "colloquial" | "conservative" | "archaic";

export interface TranslateCapabilities {
  allow_pack_upload: boolean;
  max_text_chars: number;
  max_file_upload_mb: number;
  max_pack_upload_mb: number;
  pack_idle_ttl_seconds: number;
  kaikki_offline_mounted: boolean;
  live_kaikki_enabled: boolean;
  parser_model?: string;
  parser_backend?: string;
  local_desktop_mode?: boolean;
  nvidia_gpu_detected?: boolean;
  kaikki_offline_path?: string | null;
  kaikki_entry_count?: number | null;
  check_for_updates?: boolean;
  ipa_ui_font?: "andika" | "gentium" | "system";
  ipa_readout_font?: "gentium" | "andika" | "system";
  show_advanced_typology?: boolean;
  enable_extipa?: boolean;
  enable_para_ipa?: boolean;
  show_rare_typology?: boolean;
  enable_xsampa_input?: boolean;
}

export interface ParserOption {
  id: string;
  label: string;
  installed: boolean;
  recommended_for_studio?: boolean;
  download_size_hint?: string | null;
  summary: string;
  caveat: string;
  is_warning: boolean;
}

export interface ParserInstallJob {
  job_id: string;
  model_id: string;
  use_cuda: boolean;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  stage: string;
  message: string;
  error?: string | null;
}

export interface ParserOptionsResponse {
  models: ParserOption[];
  current_model: string;
  current_backend: string;
  nvidia_gpu: { detected: boolean; name?: string | null; driver_version?: string | null };
  overlay_dir: string;
}

export interface OfflineDictionaryStatus {
  mounted: boolean;
  path: string | null;
  entry_count: number | null;
  size_bytes: number | null;
}

export interface KaikkiBuildJob {
  job_id: string;
  input_path: string;
  output_path: string;
  status: "queued" | "running" | "completed" | "failed";
  rows_scanned: number;
  entries_written: number;
  message: string;
  error?: string | null;
}

export interface UpdateCheckResponse {
  checked: boolean;
  update_available: boolean;
  current_version: string;
  latest_version?: string | null;
  release_url?: string | null;
  notes_summary?: string | null;
  check_for_updates?: boolean;
  dismissed_update_version?: string | null;
  feed_configured?: boolean;
}

export interface LanguageSummary {
  node_id: string;
  name: string;
  registers: LexicalRegister[];
}

export interface DatasetUsed {
  dataset_id?: string;
  name?: string;
  licence?: string;
  url?: string;
}

export interface PackSummary {
  pack_id: string;
  source: "server" | "ephemeral" | "local";
  filename: string;
  source_path?: string | null;
  family_name: string;
  root_node_id: string;
  languages: LanguageSummary[];
  dataset_licence_policy: DatasetLicencePolicy;
  licence_notice: string;
  datasets_used: DatasetUsed[];
}

export interface AmbiguityOption {
  option_id: string;
  label: string;
  detail: string;
  confidence: number;
  feature_patch: Record<string, string>;
  concept_override?: string | null;
  lexeme_override?: string | null;
  pos_override?: string | null;
  mark_proper_noun: boolean;
}

export interface AmbiguityPrompt {
  prompt_id: string;
  kind: "lexical_homophone" | "morphosyntactic_syncretism" | "information_asymmetry";
  token_index: number;
  source_span: string;
  context_sentence: string;
  question: string;
  options: AmbiguityOption[];
  recommended_option_id: string;
  severity?: "blocking" | "silent_default";
  category?: string;
}

export interface TranslateRequest {
  pack_id: string;
  source_lang: string;
  target_lang: string;
  text: string;
  register?: LexicalRegister | null;
  disambiguation_mode: "auto_review" | "interactive";
  manual_tags: Record<string, string>;
  include_ipa: boolean;
}

export interface TranslateResponse {
  status: "complete" | "needs_disambiguation";
  text: string;
  ipa: string | null;
  unresolved_prompts: AmbiguityPrompt[];
  applied_tags: Record<string, string>;
  oov_borrowings: string[];
  warnings: string[];
  rate_limit_notice: string | null;
  rate_limited_words: string[];
  sentence_count: number;
  paragraph_count: number;
  filename?: string | null;
}
