export interface HardwareInfo {
  gpu_name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  gpu_util_pct: number;
  gpu_temp_c: number;
  driver_version: string;
  cuda_version: string;
}

export interface ModelsInfo {
  brain: string;
  mouth: string;
  mouth_epoch: string;
  voice: string;
  ears: string;
  turn_head: string;
}

export interface FrameStat {
  frame: number;
  t_ms: number;
  ms: number;
  resample_ms?: number;
  zipformer_ms?: number;
  turn_head_ms?: number;
  mic_rms: number;
  asst_rms: number;
  mic_floor: number;
  agc_gain: number;
  is_speaking: boolean;
  in_echo_zone: boolean;
  top_tok: string;
  top_p: number;
  probs: number[];
  live_asr: string;
  gpu_util_pct: number;
  gpu_vram_mb: number;
}

export interface TurnRecord {
  turn_idx: number;
  trigger_reason: string;
  t_user_speech_start_ms: number | null;
  t_user_speech_end_ms: number | null;
  t_trigger_ms: number | null;
  detection_delay_ms: number | null;
  t_asst_audio_start_ms: number | null;
  t_asst_audio_end_ms: number | null;
  asr_ms: number | null;
  asr_audio_ms: number | null;
  brain_ttft_ms: number | null;
  brain_total_ms: number | null;
  mouth_first_clause_ms: number | null;
  mouth_tok_ms: number | null;
  vllm_ttft_ms: number | null;
  vllm_ms: number | null;
  snac_decode_ms: number | null;
  snac_tokens: number | null;
  vllm_tok_per_s: number | null;
  mouth_ttfa_ms: number | null;
  mouth_total_ms: number | null;
  asst_audio_ms: number | null;
  mouth_rtf: number | null;
  e2e_latency_ms: number | null;
  live_asr_at_trigger: string;
  user_text: string;
  asst_text_raw: string;
  asst_text_clean: string;
  was_interrupted: number;
  interrupted_at_ms: number | null;
  spoken_ms_before_interrupt: number | null;
  approved: number | null;
  reward: number;
  notes: string;
}

export interface SessionSummary {
  id: string;
  started_at: number;
  ended_at: number | null;
  duration_s: number;
  gpu_name: string;
  vram_total_mb: number;
  vram_used_mb: number;
  driver_version: string;
  cuda_version: string;
  brain_model: string;
  mouth_model: string;
  mouth_epoch: string;
  voice: string;
  ears_model: string;
  turn_head_model: string;
  audio_file: string;
  total_turns: number;
  total_interruptions: number;
  avg_asr_ms: number | null;
  avg_ttft_ms: number | null;
  avg_ttfa_ms: number | null;
  avg_e2e_ms: number | null;
  avg_step_ms: number | null;
  avg_rtf: number | null;
}

export interface TelemetryEvent {
  id?: number;
  t_ms: number;
  frame?: number;
  frame_idx?: number;
  event?: string;
  event_type?: string;
  payload_json?: string;
  [k: string]: unknown;
}

export interface SessionDetail {
  session: SessionSummary;
  turns: TurnRecord[];
  events: TelemetryEvent[];
  frames: Array<{
    frame_idx: number;
    t_ms: number;
    step_ms: number;
    mic_rms: number;
    asst_rms: number;
    is_speaking: number;
    in_echo_zone: number;
    turn_state: string;
    p_listen: number;
    p_speak: number;
    p_yield: number;
    p_backchannel: number;
    gpu_util_pct: number;
    gpu_vram_mb: number;
  }>;
}
