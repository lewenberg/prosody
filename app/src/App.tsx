import React, { useEffect, useMemo, useRef, useState } from "react";
import { StereoDuplexRecorder } from "./audioRecorder";
import type {
  FrameStat,
  HardwareInfo,
  ModelsInfo,
  SessionDetail,
  SessionSummary,
  TelemetryEvent,
  TurnRecord,
} from "./types";
import { FRAME_SAMPLES, TARGET_SR, WORKLET_CODE } from "./worklet";

const fmtMs = (v: number | null | undefined, digits = 0) =>
  typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(digits)}ms` : "—";
const fmtSec = (v: number | null | undefined) =>
  typeof v === "number" && Number.isFinite(v) ? `${(v / 1000).toFixed(2)}s` : "—";
const fmtDate = (ts: number) =>
  new Date(ts * 1000).toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
const shortModel = (name: string | undefined) => {
  if (!name) return "—";
  const tail = name.includes("/") ? name.split("/").pop() || name : name;
  return tail
    .replace(/^Meta-/i, "")
    .replace(/-Instruct(?=-|$)/i, "")
    .replace(/^whisper-large-/i, "whisper-");
};

function emptyTurn(turnIdx: number): TurnRecord {
  return {
    turn_idx: turnIdx,
    trigger_reason: "",
    t_user_speech_start_ms: null,
    t_user_speech_end_ms: null,
    t_trigger_ms: null,
    detection_delay_ms: null,
    t_asst_audio_start_ms: null,
    t_asst_audio_end_ms: null,
    asr_ms: null,
    asr_audio_ms: null,
    brain_ttft_ms: null,
    brain_total_ms: null,
    mouth_first_clause_ms: null,
    mouth_tok_ms: null,
    vllm_ttft_ms: null,
    vllm_ms: null,
    snac_decode_ms: null,
    snac_tokens: null,
    vllm_tok_per_s: null,
    mouth_ttfa_ms: null,
    mouth_total_ms: null,
    asst_audio_ms: null,
    mouth_rtf: null,
    e2e_latency_ms: null,
    live_asr_at_trigger: "",
    user_text: "",
    asst_text_raw: "",
    asst_text_clean: "",
    was_interrupted: 0,
    interrupted_at_ms: null,
    spoken_ms_before_interrupt: null,
    approved: null,
    reward: 0,
    notes: "",
  };
}

export default function App() {
  const [view, setView] = useState<"live" | "analytics" | "prompt">("live");

  // Live connection & hardware
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("Idle");
  const [sessionId, setSessionId] = useState<string>("");
  const [hw, setHw] = useState<HardwareInfo | null>(null);
  const [models, setModels] = useState<ModelsInfo | null>(null);
  const [defaultPrompt, setDefaultPrompt] = useState<string>("");
  const [persona, setPersona] = useState<string>(() => {
    localStorage.removeItem("prosody_system_prompt");
    return localStorage.getItem("prosody_system_prompt_v2") || "";
  });
  const [promptSavedMsg, setPromptSavedMsg] = useState("");
  const [tempText, setTempText] = useState(0.8);
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [micId, setMicId] = useState("");

  // Live telemetry state
  const [stat, setStat] = useState<FrameStat | null>(null);
  const [liveTurns, setLiveTurns] = useState<TurnRecord[]>([]);
  const [interruptCount, setInterruptCount] = useState(0);
  const [recSec, setRecSec] = useState(0);

  // Analytics state
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detail, setDetail] = useState<SessionDetail | null>(null);
  const [dbPath, setDbPath] = useState("");
  const [channelMode, setChannelMode] = useState<"stereo" | "user" | "asst">("stereo");
  const [playPos, setPlayPos] = useState(0);

  // Refs
  const wsRef = useRef<WebSocket | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const workletRef = useRef<AudioWorkletNode | null>(null);
  const recRef = useRef<StereoDuplexRecorder>(new StereoDuplexRecorder());
  const sessionIdRef = useRef<string>("");
  const turnsMapRef = useRef<Map<number, TurnRecord>>(new Map());
  const pendingFramesRef = useRef<FrameStat[]>([]);
  const pendingEventsRef = useRef<TelemetryEvent[]>([]);
  const pendingTurnsRef = useRef<Set<number>>(new Set());
  const flushTimerRef = useRef<number | null>(null);
  const banterEndRef = useRef<HTMLDivElement | null>(null);

  // Analytics player refs
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const playCtxRef = useRef<AudioContext | null>(null);
  const gainLRef = useRef<GainNode | null>(null);
  const gainRRef = useRef<GainNode | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Poll /health on mount
  useEffect(() => {
    fetch("/health")
      .then((r) => r.json())
      .then((d) => {
        if (d.hardware) setHw(d.hardware);
        setModels({
          brain: d.brain_model || "",
          mouth: d.mouth_model || "",
          mouth_epoch: d.mouth_epoch || "epoch_1",
          voice: "ruckus",
          ears: d.zipformer_enabled ? "whisper-large-v3-turbo" : "",
          turn_head: d.turn_head_enabled ? "4-way TurnHead" : "Zipformer + RMS",
        });
      })
      .catch(() => {});
    refreshMics(false);
    loadSessions();
  }, []);

  // Auto-scroll banter feed on new turns or live transcript
  useEffect(() => {
    banterEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [liveTurns, stat?.live_asr]);

  async function refreshMics(askPermission: boolean) {
    try {
      if (askPermission) {
        const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
        tmp.getTracks().forEach((t) => t.stop());
      }
      const devs = await navigator.mediaDevices.enumerateDevices();
      const inputs = devs.filter((d) => d.kind === "audioinput");
      setMics(inputs);
      if (!micId) {
        const builtIn = inputs.find((d) => /macbook|built-in|internal/i.test(d.label));
        if (builtIn) setMicId(builtIn.deviceId);
      }
    } catch {
      // ignore
    }
  }

  async function loadSessions() {
    try {
      const r = await fetch("/local-api/sessions");
      const d = await r.json();
      setSessions(d.sessions || []);
      setDbPath(d.db_path || "");
      if (!selectedId && d.sessions?.length) {
        selectSession(d.sessions[0].id);
      }
    } catch {
      // ignore
    }
  }

  async function selectSession(id: string) {
    setSelectedId(id);
    try {
      const r = await fetch(`/local-api/sessions/${id}`);
      const d: SessionDetail = await r.json();
      setDetail(d);
    } catch {
      // ignore
    }
  }

  async function flushTelemetry(sid: string) {
    if (!sid) return;
    const frames = pendingFramesRef.current.splice(0, pendingFramesRef.current.length);
    const events = pendingEventsRef.current.splice(0, pendingEventsRef.current.length);
    const dirtyTurnIds = Array.from(pendingTurnsRef.current);
    pendingTurnsRef.current.clear();
    const turns = dirtyTurnIds
      .map((id) => turnsMapRef.current.get(id))
      .filter((t): t is TurnRecord => Boolean(t));

    if (!frames.length && !events.length && !turns.length) return;
    try {
      await fetch(`/local-api/sessions/${sid}/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frames, events, turns }),
      });
    } catch {
      // ignore
    }
  }

  async function saveRecordingAudio(sid: string) {
    if (!sid || recRef.current.frameCount === 0) return;
    try {
      const wavBlob = recRef.current.encodeWav();
      await fetch(`/local-api/sessions/${sid}/audio`, {
        method: "POST",
        headers: { "Content-Type": "audio/wav" },
        body: wavBlob,
      });
    } catch {
      // ignore
    }
  }

  function applyTelemetryEvent(ev: TelemetryEvent) {
    pendingEventsRef.current.push(ev);
    const kind = ev.event;
    const tidx = typeof ev.turn_idx === "number" ? ev.turn_idx : null;
    if (!tidx) return;

    const cur = turnsMapRef.current.get(tidx) || emptyTurn(tidx);
    if (kind === "turn_start") {
      cur.trigger_reason = String(ev.trigger_reason || "");
      cur.t_user_speech_start_ms = typeof ev.t_user_speech_start_ms === "number" ? ev.t_user_speech_start_ms : null;
      cur.t_user_speech_end_ms = typeof ev.t_user_speech_end_ms === "number" ? ev.t_user_speech_end_ms : null;
      cur.t_trigger_ms = ev.t_ms;
      cur.detection_delay_ms =
        cur.t_user_speech_end_ms !== null ? Math.round((ev.t_ms - cur.t_user_speech_end_ms) * 10) / 10 : null;
      cur.live_asr_at_trigger = String(ev.live_asr_at_trigger || "");
    } else if (kind === "asr_done") {
      cur.asr_ms = typeof ev.asr_ms === "number" ? ev.asr_ms : null;
      cur.asr_audio_ms = typeof ev.asr_audio_ms === "number" ? ev.asr_audio_ms : null;
      cur.user_text = String(ev.user_text || "");
    } else if (kind === "brain_first_token") {
      cur.brain_ttft_ms = typeof ev.brain_ttft_ms === "number" ? ev.brain_ttft_ms : null;
    } else if (kind === "brain_done") {
      cur.brain_total_ms = typeof ev.brain_total_ms === "number" ? ev.brain_total_ms : null;
      cur.asst_text_raw = String(ev.asst_text_raw || "");
      cur.asst_text_clean = String(ev.asst_text_clean || "");
    } else if (kind === "mouth_first_clause") {
      cur.mouth_first_clause_ms = typeof ev.mouth_first_clause_ms === "number" ? ev.mouth_first_clause_ms : null;
    } else if (kind === "mouth_first_audio") {
      cur.t_asst_audio_start_ms = typeof ev.t_asst_audio_start_ms === "number" ? ev.t_asst_audio_start_ms : ev.t_ms;
      cur.mouth_ttfa_ms = typeof ev.mouth_ttfa_ms === "number" ? ev.mouth_ttfa_ms : null;
      cur.e2e_latency_ms = typeof ev.e2e_latency_ms === "number" ? ev.e2e_latency_ms : null;
      cur.mouth_tok_ms = typeof ev.mouth_tok_ms === "number" ? ev.mouth_tok_ms : cur.mouth_tok_ms;
      cur.vllm_ttft_ms = typeof ev.vllm_ttft_ms === "number" ? ev.vllm_ttft_ms : cur.vllm_ttft_ms;
    } else if (kind === "mouth_done") {
      cur.t_asst_audio_end_ms = typeof ev.t_asst_audio_end_ms === "number" ? ev.t_asst_audio_end_ms : ev.t_ms;
      cur.mouth_total_ms = typeof ev.mouth_total_ms === "number" ? ev.mouth_total_ms : null;
      cur.asst_audio_ms = typeof ev.asst_audio_ms === "number" ? ev.asst_audio_ms : null;
      cur.mouth_rtf = typeof ev.mouth_rtf === "number" ? ev.mouth_rtf : null;
      cur.mouth_tok_ms = typeof ev.mouth_tok_ms === "number" ? ev.mouth_tok_ms : cur.mouth_tok_ms;
      cur.vllm_ttft_ms = typeof ev.vllm_ttft_ms === "number" ? ev.vllm_ttft_ms : cur.vllm_ttft_ms;
      cur.vllm_ms = typeof ev.vllm_ms === "number" ? ev.vllm_ms : cur.vllm_ms;
      cur.snac_decode_ms = typeof ev.snac_decode_ms === "number" ? ev.snac_decode_ms : cur.snac_decode_ms;
      cur.snac_tokens = typeof ev.snac_tokens === "number" ? ev.snac_tokens : cur.snac_tokens;
      cur.vllm_tok_per_s = typeof ev.vllm_tok_per_s === "number" ? ev.vllm_tok_per_s : cur.vllm_tok_per_s;
    } else if (kind === "interruption") {
      cur.was_interrupted = 1;
      cur.interrupted_at_ms = ev.t_ms;
      cur.spoken_ms_before_interrupt =
        typeof ev.spoken_ms_before_interrupt === "number" ? ev.spoken_ms_before_interrupt : null;
      setInterruptCount((c) => c + 1);
    }

    turnsMapRef.current.set(tidx, cur);
    pendingTurnsRef.current.add(tidx);
    setLiveTurns(Array.from(turnsMapRef.current.values()).sort((a, b) => a.turn_idx - b.turn_idx));
  }

  async function startSession() {
    setStatus("Connecting...");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: micId ? { exact: micId } : undefined,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
    streamRef.current = stream;

    const ctx = new AudioContext({ sampleRate: TARGET_SR });
    audioCtxRef.current = ctx;
    const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    await ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);

    const src = ctx.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(ctx, "duplex-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    workletRef.current = worklet;
    src.connect(worklet);
    worklet.connect(ctx.destination);

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      setStatus("Live");
      setRunning(true);
      recRef.current.reset();
      turnsMapRef.current.clear();
      setLiveTurns([]);
      setInterruptCount(0);
      setRecSec(0);
      ws.send(
        JSON.stringify({
          type: "start",
          temp_text: tempText,
          ...(persona.trim() ? { persona } : {}),
        })
      );
      flushTimerRef.current = window.setInterval(() => {
        if (sessionIdRef.current) flushTelemetry(sessionIdRef.current);
      }, 1500);
    };

    ws.onmessage = async (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const asstPcm = new Float32Array(ev.data);
        recRef.current.pushAsstFrame(asstPcm);
        worklet.port.postMessage(ev.data, [ev.data]);
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "ready") {
        const sid = msg.session_id || crypto.randomUUID().slice(0, 12);
        sessionIdRef.current = sid;
        setSessionId(sid);
        if (msg.system_prompt && !persona) setPersona(msg.system_prompt);
        if (msg.hardware) setHw(msg.hardware);
        if (msg.models) setModels(msg.models);
        await fetch("/local-api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            id: sid,
            started_at: Date.now() / 1000,
            hardware: msg.hardware,
            models: msg.models,
            sample_rate: msg.sr || TARGET_SR,
            frame_samples: msg.frame_samples || FRAME_SAMPLES,
            system_prompt: msg.system_prompt || "",
          }),
        });
      } else if (msg.type === "config_ok") {
        setPromptSavedMsg("Applied live");
        if (msg.brain_model) {
          setModels((prev) => (prev ? { ...prev, brain: msg.brain_model } : prev));
        }
        setTimeout(() => setPromptSavedMsg(""), 1800);
      } else if (msg.type === "clear_audio") {
        worklet.port.postMessage({ type: "clear" });
      } else if (msg.type === "telemetry") {
        applyTelemetryEvent(msg);
      } else if (msg.type === "stats") {
        setStat(msg);
        setRecSec(Math.round(recRef.current.durationSeconds * 10) / 10);
        pendingFramesRef.current.push(msg);
        if (msg.gpu_vram_mb) {
          setHw((prev) =>
            prev ? { ...prev, vram_used_mb: msg.gpu_vram_mb, gpu_util_pct: msg.gpu_util_pct ?? prev.gpu_util_pct } : prev
          );
        }
      }
    };

    ws.onclose = () => {
      stopSession();
    };

    worklet.port.onmessage = (e) => {
      const frame = new Float32Array(e.data.frame);
      recRef.current.pushUserFrame(frame);
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(e.data.frame);
      }
    };
  }

  async function stopSession() {
    if (flushTimerRef.current) {
      clearInterval(flushTimerRef.current);
      flushTimerRef.current = null;
    }
    const sid = sessionIdRef.current;
    wsRef.current?.close();
    wsRef.current = null;
    workletRef.current?.disconnect();
    workletRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    await audioCtxRef.current?.close().catch(() => {});
    audioCtxRef.current = null;
    setRunning(false);
    setStatus("Idle");

    if (sid) {
      await flushTelemetry(sid);
      await saveRecordingAudio(sid);
      await loadSessions();
      if (selectedId === sid) selectSession(sid);
    }
  }

  async function resetConversation() {
    const oldSid = sessionIdRef.current;
    if (oldSid) {
      await flushTelemetry(oldSid);
      await saveRecordingAudio(oldSid);
      loadSessions();
    }
    recRef.current.reset();
    turnsMapRef.current.clear();
    setLiveTurns([]);
    setInterruptCount(0);
    setRecSec(0);
    workletRef.current?.port.postMessage({ type: "clear" });
    wsRef.current?.send(
      JSON.stringify({
        type: "reset",
        temp_text: tempText,
        ...(persona.trim() ? { persona } : {}),
      })
    );
  }

  function applyLiveConfig(nextPersona?: string) {
    const p = nextPersona ?? persona;
    localStorage.setItem("prosody_system_prompt_v2", p);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "config", persona: p, temp_text: tempText }));
    } else {
      setPromptSavedMsg("Saved (applies on connect)");
      setTimeout(() => setPromptSavedMsg(""), 1800);
    }
  }

  function resetDefaultPrompt() {
    if (!defaultPrompt) return;
    setPersona(defaultPrompt);
    localStorage.removeItem("prosody_system_prompt");
    localStorage.removeItem("prosody_system_prompt_v2");
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "config", persona: defaultPrompt, temp_text: tempText }));
      setPromptSavedMsg("Reset to default (applied live)");
    } else {
      setPromptSavedMsg("Reset to default");
    }
    setTimeout(() => setPromptSavedMsg(""), 1800);
  }

  useEffect(() => {
    fetch("/local-api/default-prompt")
      .then((r) => r.json())
      .then((data) => {
        if (data?.prompt) {
          setDefaultPrompt(data.prompt);
          setPersona((prev) => (prev ? prev : data.prompt));
        }
      })
      .catch(() => {});
  }, []);

  async function setTurnApproved(sid: string, turnIdx: number, next: 1 | -1 | null) {
    if (!sid) return;
    // Update live state immediately
    const existing = turnsMapRef.current.get(turnIdx);
    if (existing && sid === sessionIdRef.current) {
      const updated = { ...existing, approved: next };
      turnsMapRef.current.set(turnIdx, updated);
      setLiveTurns(Array.from(turnsMapRef.current.values()).sort((a, b) => a.turn_idx - b.turn_idx));
    }
    if (detail && detail.session.id === sid) {
      setDetail({
        ...detail,
        turns: detail.turns.map((t) => (t.turn_idx === turnIdx ? { ...t, approved: next } : t)),
      });
    }
    try {
      await fetch(`/local-api/sessions/${sid}/turns/${turnIdx}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved: next }),
      });
    } catch {
      // ignore
    }
  }

  function ensurePlaybackRouting() {
    const el = audioElRef.current;
    if (!el || playCtxRef.current) return;
    const ctx = new AudioContext();
    const src = ctx.createMediaElementSource(el);
    const splitter = ctx.createChannelSplitter(2);
    const gL = ctx.createGain();
    const gR = ctx.createGain();
    const merger = ctx.createChannelMerger(2);
    src.connect(splitter);
    splitter.connect(gL, 0);
    splitter.connect(gR, 1);
    gL.connect(merger, 0, 0);
    gR.connect(merger, 0, 1);
    merger.connect(ctx.destination);
    playCtxRef.current = ctx;
    gainLRef.current = gL;
    gainRRef.current = gR;
  }

  useEffect(() => {
    if (!gainLRef.current || !gainRRef.current) return;
    gainLRef.current.gain.value = channelMode === "asst" ? 0 : 1;
    gainRRef.current.gain.value = channelMode === "user" ? 0 : 1;
  }, [channelMode]);

  useEffect(() => {
    if (view !== "analytics") return;
    const canvas = canvasRef.current;
    if (!canvas || !detail) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const W = (canvas.width = canvas.clientWidth * 2);
    const H = (canvas.height = canvas.clientHeight * 2);
    ctx.clearRect(0, 0, W, H);

    const frames = detail.frames || [];
    const maxT = Math.max(
      detail.session.duration_s * 1000,
      frames.length ? frames[frames.length - 1].t_ms : 1000,
      1000
    );

    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();

    for (const f of frames) {
      const x = (f.t_ms / maxT) * W;
      const uh = Math.min(H / 2 - 6, f.mic_rms * 700);
      const ah = Math.min(H / 2 - 6, f.asst_rms * 500);
      if (uh > 1) {
        ctx.fillStyle = "rgba(96, 165, 250, 0.85)";
        ctx.fillRect(x, H / 2 - uh, Math.max(2, W / Math.max(frames.length, 1)), uh);
      }
      if (ah > 1) {
        ctx.fillStyle = "rgba(52, 211, 153, 0.85)";
        ctx.fillRect(x, H / 2, Math.max(2, W / Math.max(frames.length, 1)), ah);
      }
    }

    for (const t of detail.turns) {
      if (t.t_trigger_ms != null) {
        const x = (t.t_trigger_ms / maxT) * W;
        ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
      if (t.was_interrupted && t.interrupted_at_ms != null) {
        const x = (t.interrupted_at_ms / maxT) * W;
        ctx.strokeStyle = "#f87171";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
    }

    if (playPos > 0) {
      const px = ((playPos * 1000) / maxT) * W;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, H);
      ctx.stroke();
    }
  }, [detail, playPos, view]);

  const lastTurn = useMemo(() => (liveTurns.length ? liveTurns[liveTurns.length - 1] : null), [liveTurns]);
  const vramPct = hw?.vram_total_mb ? Math.min(100, (hw.vram_used_mb / hw.vram_total_mb) * 100) : 0;
  const topState = (stat?.top_tok || (running ? "LISTEN" : "IDLE")).toUpperCase();
  const stateClass =
    topState === "SPEAK" ? "speak" : topState === "YIELD" ? "yield" : running ? "live" : "";

  return (
    <div className="shell">
      {/* ─── Left Sidebar ───────────────────────────────────────────────── */}
      <aside className="left-rail">
        <div className="rail-head">
          <div className="rail-brand">
            <svg className="brand-mark" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
              <circle cx="12" cy="12" r="9" opacity="0.45" />
              <path d="M8 12c1-3 2-3 3 0s2 3 3 0 2-3 2 0" strokeLinecap="round" />
            </svg>
            <span>prosody</span>
          </div>
          <span className={`status-dot ${running ? "live" : ""}`} title={status} />
        </div>

        <nav className="rail-nav">
          <button
            className={`nav-item ${view === "live" ? "active" : ""}`}
            onClick={() => setView("live")}
          >
            <span className="nav-item-left">
              <span className={`nav-ring ${running ? "live" : ""}`} />
              <span>Live</span>
            </span>
            {running && <span className="nav-badge">{recSec.toFixed(0)}s</span>}
          </button>

          <button
            className={`nav-item ${view === "analytics" ? "active" : ""}`}
            onClick={() => {
              setView("analytics");
              loadSessions();
            }}
          >
            <span className="nav-item-left">
              <span className="nav-ring" />
              <span>Analytics</span>
            </span>
            <span className="nav-badge">{sessions.length}</span>
          </button>

          <button
            className={`nav-item ${view === "prompt" ? "active" : ""}`}
            onClick={() => setView("prompt")}
          >
            <span className="nav-item-left">
              <span className="nav-ring" />
              <span>Prompt</span>
            </span>
          </button>
        </nav>

        {sessions.length > 0 && (
          <>
            <div className="rail-section-label">Recent Sessions</div>
            <div className="rail-sessions">
              {sessions.slice(0, 14).map((s) => (
                <button
                  key={s.id}
                  className={`rail-session-btn ${view === "analytics" && selectedId === s.id ? "active" : ""}`}
                  onClick={() => {
                    selectSession(s.id);
                    setView("analytics");
                  }}
                >
                  <span className="mono">{s.id.slice(0, 8)}</span>
                  <span>{s.total_turns}t · {s.duration_s ? `${s.duration_s.toFixed(0)}s` : "—"}</span>
                </button>
              ))}
            </div>
          </>
        )}

        <div className="rail-footer" title={hw?.gpu_name || "GPU VRAM"}>
          <span>VRAM</span>
          <div className="vram-track">
            <div className="vram-fill" style={{ width: `${vramPct}%` }} />
          </div>
        </div>
      </aside>

      {/* ─── Center Pane ────────────────────────────────────────────────── */}
      <main className="center-pane">
        {view === "live" && (
          <>
            <div className="center-header">
              <div className="center-header-left">
                <span className="center-title">
                  {running ? `Session ${sessionId || "connecting"}` : "Full-Duplex Voice"}
                </span>
                {running && (
                  <span className="rec-chip">
                    <span className="rec-dot" />
                    REC {recSec.toFixed(1)}s
                  </span>
                )}
              </div>
              <button className="ghost-btn" disabled={!running} onClick={resetConversation}>
                New Session
              </button>
            </div>

            <div className="banter-scroll">
              <div className="banter-inner">
                {liveTurns.length === 0 && !stat?.live_asr ? (
                  <div className="banter-empty">
                    <div className="banter-empty-title">
                      {running ? "Listening — just start talking" : "Start a voice session"}
                    </div>
                    <div className="banter-empty-sub">
                      {running
                        ? "Speak naturally or interrupt mid-sentence. Everything is recorded in 24 kHz stereo."
                        : "Hit Start Voice below to talk live with Uncle Ruckus on local Blackwell."}
                    </div>
                  </div>
                ) : (
                  <>
                    {liveTurns.map((t) => (
                      <div key={t.turn_idx} className="turn-block">
                        <div className="turn-row">
                          <div className="turn-content">
                            {t.user_text && (
                              <div className="msg-group">
                                <span className="msg-speaker">You</span>
                                <div className="msg-body user">{t.user_text}</div>
                              </div>
                            )}
                            {t.asst_text_clean && (
                              <div className="msg-group">
                                <span className="msg-speaker ruckus">Ruckus</span>
                                <div className="msg-body">{t.asst_text_clean}</div>
                              </div>
                            )}
                            <div className="turn-foot">
                              <span>#{t.turn_idx}</span>
                              {t.detection_delay_ms != null && <span>detect {fmtMs(t.detection_delay_ms)}</span>}
                              {t.asr_ms != null && <span>ASR {fmtMs(t.asr_ms)}</span>}
                              {t.brain_ttft_ms != null && <span>TTFT {fmtMs(t.brain_ttft_ms)}</span>}
                              {t.mouth_ttfa_ms != null && <span>TTFA {fmtMs(t.mouth_ttfa_ms)}</span>}
                              {t.e2e_latency_ms != null && <span>E2E {fmtMs(t.e2e_latency_ms)}</span>}
                              {t.was_interrupted ? (
                                <span className="turn-barge">
                                  Interrupted @ {fmtSec(t.interrupted_at_ms)}
                                </span>
                              ) : null}
                            </div>
                          </div>

                          <div className="turn-actions">
                            <button
                              className={`mark-btn ${t.approved === 1 ? "approved" : ""}`}
                              title="Approve — audio & duplex were good"
                              onClick={() =>
                                setTurnApproved(sessionIdRef.current, t.turn_idx, t.approved === 1 ? null : 1)
                              }
                            >
                              ✓
                            </button>
                            <button
                              className={`mark-btn ${t.approved === -1 ? "rejected" : ""}`}
                              title="Reject — audio or duplex issue"
                              onClick={() =>
                                setTurnApproved(sessionIdRef.current, t.turn_idx, t.approved === -1 ? null : -1)
                              }
                            >
                              ✕
                            </button>
                          </div>
                        </div>
                      </div>
                    ))}

                    {running && stat?.live_asr && (
                      <div className="turn-block">
                        <div className="msg-group">
                          <span className="msg-speaker">You</span>
                          <div className="msg-body live-draft">{stat.live_asr}</div>
                        </div>
                      </div>
                    )}
                  </>
                )}
                <div ref={banterEndRef} />
              </div>
            </div>

            <div className="voice-dock">
              <div className="dock-meters">
                <div className="mini-meter">
                  <span className="mini-meter-label">You</span>
                  <div className="mini-bar">
                    <div className="mini-fill" style={{ width: `${Math.min(100, (stat?.mic_rms || 0) * 500)}%` }} />
                  </div>
                </div>
                <div className="mini-meter">
                  <span className="mini-meter-label">Ruckus</span>
                  <div className="mini-bar">
                    <div
                      className="mini-fill asst"
                      style={{ width: `${Math.min(100, (stat?.asst_rms || 0) * 500)}%` }}
                    />
                  </div>
                </div>
              </div>

              <button
                className={`voice-btn ${running ? "live" : ""}`}
                onClick={running ? stopSession : startSession}
              >
                {running ? "Stop & Save" : "Start Voice"}
              </button>

              <div className="dock-state">
                {running ? (topState === "SPEAK" ? "Ruckus speaking" : "Listening") : "Disconnected"}
              </div>
            </div>
          </>
        )}

        {view === "analytics" && (
          <>
            <div className="center-header">
              <div className="center-header-left">
                <span className="center-title">Analytics</span>
                <span className="section-sub mono">{dbPath || "app/data/telemetry.sqlite"}</span>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                {detail && (
                  <a href={`/local-api/sessions/${detail.session.id}/export.jsonl`} download>
                    <button className="ghost-btn">Export RL JSONL</button>
                  </a>
                )}
                <button className="ghost-btn" onClick={loadSessions}>
                  Refresh
                </button>
              </div>
            </div>

            <div className="analytics-scroll">
              {detail && (
                <div className="section-block">
                  <div className="section-head">
                    <div>
                      <span className="section-title mono">{detail.session.id}</span>
                      <span className="section-sub" style={{ marginLeft: 10 }}>
                        {detail.session.gpu_name} · {detail.session.mouth_epoch} · Blue You · Green Ruckus · Red Barge-in
                      </span>
                    </div>
                    <div className="seg-group">
                      <button
                        className={`seg-btn ${channelMode === "stereo" ? "active" : ""}`}
                        onClick={() => setChannelMode("stereo")}
                      >
                        Stereo
                      </button>
                      <button
                        className={`seg-btn ${channelMode === "user" ? "active" : ""}`}
                        onClick={() => setChannelMode("user")}
                      >
                        You
                      </button>
                      <button
                        className={`seg-btn ${channelMode === "asst" ? "active" : ""}`}
                        onClick={() => setChannelMode("asst")}
                      >
                        Ruckus
                      </button>
                    </div>
                  </div>

                  <canvas
                    ref={canvasRef}
                    className="timeline"
                    onClick={(e) => {
                      const el = audioElRef.current;
                      if (!el || !detail.session.duration_s) return;
                      const rect = e.currentTarget.getBoundingClientRect();
                      const frac = (e.clientX - rect.left) / rect.width;
                      el.currentTime = frac * detail.session.duration_s;
                      setPlayPos(el.currentTime);
                    }}
                  />

                  {detail.session.audio_file && (
                    <audio
                      ref={audioElRef}
                      className="player"
                      controls
                      src={`/local-api/sessions/${detail.session.id}/audio.wav`}
                      onPlay={() => {
                        ensurePlaybackRouting();
                        playCtxRef.current?.resume();
                      }}
                      onTimeUpdate={(e) => setPlayPos(e.currentTarget.currentTime)}
                    />
                  )}

                  <div className="data-table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Trigger</th>
                          <th>Detect</th>
                          <th>ASR</th>
                          <th>TTFT</th>
                          <th>vLLM</th>
                          <th>tok/s</th>
                          <th>SNAC</th>
                          <th>TTFA</th>
                          <th>E2E</th>
                          <th>RTF</th>
                          <th>Barge-in</th>
                          <th>Quality</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.turns.map((t) => (
                          <React.Fragment key={t.turn_idx}>
                            <tr>
                              <td>{t.turn_idx}</td>
                              <td>{t.trigger_reason || "—"}</td>
                              <td>{fmtMs(t.detection_delay_ms)}</td>
                              <td>{fmtMs(t.asr_ms)}</td>
                              <td>{fmtMs(t.brain_ttft_ms)}</td>
                              <td>{fmtMs(t.vllm_ttft_ms)}</td>
                              <td>{t.vllm_tok_per_s ? `${t.vllm_tok_per_s}` : "—"}</td>
                              <td>{fmtMs(t.snac_decode_ms)}</td>
                              <td>{fmtMs(t.mouth_ttfa_ms)}</td>
                              <td>{fmtMs(t.e2e_latency_ms)}</td>
                              <td>{t.mouth_rtf ? `${t.mouth_rtf}x` : "—"}</td>
                              <td style={{ color: t.was_interrupted ? "var(--coral)" : undefined }}>
                                {t.was_interrupted ? fmtSec(t.interrupted_at_ms) : "—"}
                              </td>
                              <td>
                                <div style={{ display: "flex", gap: 4 }}>
                                  <button
                                    className={`reward-btn ${t.approved === 1 ? "pos" : ""}`}
                                    title="Approve — audio & duplex good"
                                    onClick={() =>
                                      setTurnApproved(detail.session.id, t.turn_idx, t.approved === 1 ? null : 1)
                                    }
                                  >
                                    ✓
                                  </button>
                                  <button
                                    className={`reward-btn ${t.approved === -1 ? "neg" : ""}`}
                                    title="Reject — audio or duplex issue"
                                    onClick={() =>
                                      setTurnApproved(detail.session.id, t.turn_idx, t.approved === -1 ? null : -1)
                                    }
                                  >
                                    ✕
                                  </button>
                                </div>
                              </td>
                            </tr>
                            <tr className="turn-transcript-row">
                              <td colSpan={13}>
                                <div style={{ color: "#d4d4dc" }}>
                                  <span className="muted mono">
                                    [{fmtSec(t.t_user_speech_start_ms)} → {fmtSec(t.t_user_speech_end_ms)}]
                                  </span>{" "}
                                  <strong>You:</strong> {t.user_text || "—"}
                                </div>
                                <div style={{ marginTop: 2 }}>
                                  <span className="muted mono">
                                    [{fmtSec(t.t_asst_audio_start_ms)} → {fmtSec(t.t_asst_audio_end_ms)}]
                                  </span>{" "}
                                  <strong>Ruckus:</strong> {t.asst_text_clean || "—"}
                                </div>
                              </td>
                            </tr>
                          </React.Fragment>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="section-block">
                <div className="section-head">
                  <span className="section-title">All Recorded Sessions ({sessions.length})</span>
                </div>
                <div className="data-table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Session</th>
                        <th>Started</th>
                        <th>GPU</th>
                        <th>Epoch</th>
                        <th>Dur</th>
                        <th>Turns</th>
                        <th>Barge-ins</th>
                        <th>Avg ASR</th>
                        <th>Avg TTFT</th>
                        <th>Avg TTFA</th>
                        <th>Avg E2E</th>
                        <th>RTF</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sessions.map((s) => (
                        <tr
                          key={s.id}
                          className={`clickable ${selectedId === s.id ? "selected" : ""}`}
                          onClick={() => selectSession(s.id)}
                        >
                          <td className="mono">{s.id}</td>
                          <td>{fmtDate(s.started_at)}</td>
                          <td>{s.gpu_name || "—"}</td>
                          <td>{s.mouth_epoch || "—"}</td>
                          <td>{s.duration_s ? `${s.duration_s.toFixed(1)}s` : "—"}</td>
                          <td>{s.total_turns}</td>
                          <td style={{ color: s.total_interruptions ? "var(--coral)" : undefined }}>
                            {s.total_interruptions}
                          </td>
                          <td>{fmtMs(s.avg_asr_ms)}</td>
                          <td>{fmtMs(s.avg_ttft_ms)}</td>
                          <td>{fmtMs(s.avg_ttfa_ms)}</td>
                          <td>{fmtMs(s.avg_e2e_ms)}</td>
                          <td>{s.avg_rtf ? `${s.avg_rtf}x` : "—"}</td>
                        </tr>
                      ))}
                      {sessions.length === 0 && (
                        <tr>
                          <td colSpan={12} className="muted">
                            No sessions recorded yet.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        )}

        {view === "prompt" && (
          <>
            <div className="center-header">
              <div className="center-header-left">
                <span className="center-title">System Prompt (Live Control)</span>
                {promptSavedMsg && <span className="section-sub">{promptSavedMsg}</span>}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button className="ghost-btn" onClick={resetDefaultPrompt}>
                  Reset Default
                </button>
                <button className="solid-btn" onClick={() => applyLiveConfig()}>
                  Apply Live
                </button>
              </div>
            </div>
            <div className="prompt-pane">
              <textarea
                className="prompt-textarea"
                value={persona}
                onChange={(e) => setPersona(e.target.value)}
                placeholder="Enter system prompt..."
              />
            </div>
          </>
        )}
      </main>

      {/* ─── Right Sidebar (Live Stats — Aeon Code Key-Value Layout) ────── */}
      <aside className="right-rail">
        <div className="right-title" title={sessionId || "Live Telemetry"}>
          {running && sessionId ? `session · ${sessionId}` : "live telemetry"}
        </div>

        <div className="kv-list">
          <div className="kv-row">
            <span className="kv-key">State</span>
            <span className={`kv-val ${stateClass}`}>{topState}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Brain</span>
            <span className="kv-val" title={models?.brain || ""}>
              {shortModel(models?.brain)}
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Mouth</span>
            <span className="kv-val" title={models?.mouth || ""}>
              {models?.mouth_epoch || "—"}
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Ears</span>
            <span className="kv-val" title={models?.ears || ""}>
              {shortModel(models?.ears)}
            </span>
          </div>

          <div className="kv-sep" />

          <div className="kv-row">
            <span className="kv-key">80ms Step</span>
            <span className="kv-val">{stat ? `${stat.ms}ms` : "—"}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">End Detect</span>
            <span className="kv-val">{fmtMs(lastTurn?.detection_delay_ms)}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Whisper ASR</span>
            <span className="kv-val">{fmtMs(lastTurn?.asr_ms)}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Brain TTFT</span>
            <span className="kv-val">{fmtMs(lastTurn?.brain_ttft_ms)}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">vLLM Mouth</span>
            <span className="kv-val">
              {lastTurn?.vllm_ttft_ms != null
                ? `${Math.round(lastTurn.vllm_ttft_ms)}ms${lastTurn.vllm_tok_per_s ? ` · ${Math.round(lastTurn.vllm_tok_per_s)}t/s` : ""}`
                : "—"}
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">SNAC Dec</span>
            <span className="kv-val">{fmtMs(lastTurn?.snac_decode_ms)}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">TTFA / E2E</span>
            <span className="kv-val">
              {fmtMs(lastTurn?.mouth_ttfa_ms)} / {fmtMs(lastTurn?.e2e_latency_ms)}
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">RTF</span>
            <span className="kv-val">{lastTurn?.mouth_rtf ? `${lastTurn.mouth_rtf}x` : "—"}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Turns</span>
            <span className="kv-val">{liveTurns.length}</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Interrupts</span>
            <span className={`kv-val ${interruptCount > 0 ? "bad" : ""}`}>{interruptCount}</span>
          </div>

          <div className="kv-sep" />

          <div className="kv-row">
            <span className="kv-key">Mic</span>
            <select
              className="right-select"
              value={micId}
              onChange={(e) => setMicId(e.target.value)}
              onFocus={() => {
                if (mics.length === 0) refreshMics(true);
              }}
            >
              <option value="">Auto</option>
              {mics.map((m) => (
                <option key={m.deviceId} value={m.deviceId}>
                  {m.label || m.deviceId.slice(0, 8)}
                </option>
              ))}
            </select>
          </div>
          <div className="kv-row">
            <span className="kv-key">Temp</span>
            <input
              className="right-num"
              type="number"
              step={0.1}
              min={0}
              max={1.5}
              value={tempText}
              onChange={(e) => setTempText(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="right-footer">
          <span>
            {hw?.vram_total_mb ? `${(hw.vram_used_mb / 1024).toFixed(1)} GB` : "—"}
          </span>
          <span>
            {hw ? `${hw.gpu_util_pct}% GPU · ${hw.gpu_temp_c}°C` : "No GPU"}
          </span>
        </div>
      </aside>
    </div>
  );
}
