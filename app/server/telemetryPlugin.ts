import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";
// Node 22.5+ built-in SQLite (zero native rebuilds)
import { DatabaseSync } from "node:sqlite";

const DATA_DIR = path.resolve(__dirname, "..", "data");
const REC_DIR = path.join(DATA_DIR, "recordings");
const DB_PATH = path.join(DATA_DIR, "telemetry.sqlite");

function ensureStorage(): DatabaseSync {
  fs.mkdirSync(REC_DIR, { recursive: true });
  const db = new DatabaseSync(DB_PATH);
  db.exec(`
    PRAGMA journal_mode = WAL;
    CREATE TABLE IF NOT EXISTS sessions (
      id TEXT PRIMARY KEY,
      started_at REAL NOT NULL,
      ended_at REAL,
      duration_s REAL DEFAULT 0,
      gpu_name TEXT DEFAULT '',
      vram_total_mb INTEGER DEFAULT 0,
      vram_used_mb INTEGER DEFAULT 0,
      driver_version TEXT DEFAULT '',
      cuda_version TEXT DEFAULT '',
      brain_model TEXT DEFAULT '',
      mouth_model TEXT DEFAULT '',
      mouth_epoch TEXT DEFAULT '',
      voice TEXT DEFAULT '',
      ears_model TEXT DEFAULT '',
      turn_head_model TEXT DEFAULT '',
      sample_rate INTEGER DEFAULT 24000,
      frame_samples INTEGER DEFAULT 1920,
      system_prompt TEXT DEFAULT '',
      audio_file TEXT DEFAULT '',
      total_turns INTEGER DEFAULT 0,
      total_interruptions INTEGER DEFAULT 0,
      avg_asr_ms REAL,
      avg_ttft_ms REAL,
      avg_ttfa_ms REAL,
      avg_e2e_ms REAL,
      avg_step_ms REAL,
      avg_rtf REAL
    );
    CREATE TABLE IF NOT EXISTS turns (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id TEXT NOT NULL,
      turn_idx INTEGER NOT NULL,
      trigger_reason TEXT DEFAULT '',
      t_user_speech_start_ms REAL,
      t_user_speech_end_ms REAL,
      t_trigger_ms REAL,
      detection_delay_ms REAL,
      t_asst_audio_start_ms REAL,
      t_asst_audio_end_ms REAL,
      asr_ms REAL,
      asr_audio_ms REAL,
      brain_ttft_ms REAL,
      brain_total_ms REAL,
      mouth_first_clause_ms REAL,
      mouth_tok_ms REAL,
      vllm_ttft_ms REAL,
      vllm_ms REAL,
      snac_decode_ms REAL,
      snac_tokens INTEGER,
      vllm_tok_per_s REAL,
      mouth_ttfa_ms REAL,
      mouth_total_ms REAL,
      asst_audio_ms REAL,
      mouth_rtf REAL,
      e2e_latency_ms REAL,
      live_asr_at_trigger TEXT DEFAULT '',
      user_text TEXT DEFAULT '',
      asst_text_raw TEXT DEFAULT '',
      asst_text_clean TEXT DEFAULT '',
      was_interrupted INTEGER DEFAULT 0,
      interrupted_at_ms REAL,
      spoken_ms_before_interrupt REAL,
      approved INTEGER DEFAULT NULL,
      reward INTEGER DEFAULT 0,
      notes TEXT DEFAULT '',
      UNIQUE(session_id, turn_idx)
    );
    CREATE TABLE IF NOT EXISTS events (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id TEXT NOT NULL,
      t_ms REAL NOT NULL,
      frame_idx INTEGER DEFAULT 0,
      event_type TEXT NOT NULL,
      payload_json TEXT DEFAULT '{}'
    );
    CREATE TABLE IF NOT EXISTS frames (
      session_id TEXT NOT NULL,
      frame_idx INTEGER NOT NULL,
      t_ms REAL NOT NULL,
      step_ms REAL DEFAULT 0,
      resample_ms REAL DEFAULT 0,
      zipformer_ms REAL DEFAULT 0,
      turn_head_ms REAL DEFAULT 0,
      mic_rms REAL DEFAULT 0,
      asst_rms REAL DEFAULT 0,
      mic_floor REAL DEFAULT 0,
      agc_gain REAL DEFAULT 1,
      is_speaking INTEGER DEFAULT 0,
      in_echo_zone INTEGER DEFAULT 0,
      turn_state TEXT DEFAULT 'LISTEN',
      p_listen REAL DEFAULT 1,
      p_speak REAL DEFAULT 0,
      p_yield REAL DEFAULT 0,
      p_backchannel REAL DEFAULT 0,
      live_asr TEXT DEFAULT '',
      gpu_util_pct INTEGER DEFAULT 0,
      gpu_vram_mb INTEGER DEFAULT 0,
      PRIMARY KEY (session_id, frame_idx)
    );
    CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
    CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, t_ms);
    CREATE INDEX IF NOT EXISTS idx_frames_session ON frames(session_id, frame_idx);
  `);
  // Non-destructive migration: add nullable `approved` column (1=good, -1=bad, NULL=unmarked)
  const turnCols = db.prepare(`PRAGMA table_info(turns)`).all() as Array<{ name: string }>;
  if (!turnCols.some((c) => c.name === "approved")) {
    db.exec(`ALTER TABLE turns ADD COLUMN approved INTEGER DEFAULT NULL`);
  }
  return db;
}

function readBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

function sendJson(res: ServerResponse, status: number, data: unknown): void {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json");
  res.end(JSON.stringify(data));
}

function recomputeSessionStats(db: DatabaseSync, sessionId: string): void {
  const turns = db
    .prepare(
      `SELECT asr_ms, brain_ttft_ms, mouth_ttfa_ms, e2e_latency_ms, mouth_rtf, was_interrupted
       FROM turns WHERE session_id = ?`
    )
    .all(sessionId) as Array<Record<string, number | null>>;
  const frameAgg = db
    .prepare(`SELECT COUNT(*) as n, AVG(step_ms) as avg_step, MAX(t_ms) as max_t FROM frames WHERE session_id = ?`)
    .get(sessionId) as { n: number; avg_step: number | null; max_t: number | null } | undefined;

  const avg = (vals: Array<number | null | undefined>) => {
    const nums = vals.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return nums.length ? Math.round((nums.reduce((a, b) => a + b, 0) / nums.length) * 10) / 10 : null;
  };
  const avgRtf = (vals: Array<number | null | undefined>) => {
    const nums = vals.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return nums.length ? Math.round((nums.reduce((a, b) => a + b, 0) / nums.length) * 1000) / 1000 : null;
  };

  const interruptions = turns.filter((t) => t.was_interrupted === 1).length;
  const durS = frameAgg?.max_t ? Math.round((frameAgg.max_t / 1000) * 10) / 10 : 0;
  db.prepare(
    `UPDATE sessions SET
      ended_at = COALESCE(ended_at, ?),
      duration_s = CASE WHEN ? > duration_s THEN ? ELSE duration_s END,
      total_turns = ?,
      total_interruptions = ?,
      avg_asr_ms = ?,
      avg_ttft_ms = ?,
      avg_ttfa_ms = ?,
      avg_e2e_ms = ?,
      avg_step_ms = ?,
      avg_rtf = ?
    WHERE id = ?`
  ).run(
    Date.now() / 1000,
    durS,
    durS,
    turns.length,
    interruptions,
    avg(turns.map((t) => t.asr_ms)),
    avg(turns.map((t) => t.brain_ttft_ms)),
    avg(turns.map((t) => t.mouth_ttfa_ms)),
    avg(turns.map((t) => t.e2e_latency_ms)),
    frameAgg?.avg_step ? Math.round(frameAgg.avg_step * 10) / 10 : null,
    avgRtf(turns.map((t) => t.mouth_rtf)),
    sessionId
  );
}

export function telemetryPlugin(): Plugin {
  let db: DatabaseSync | null = null;
  const getDb = () => {
    if (!db) db = ensureStorage();
    return db;
  };

  return {
    name: "prosody-telemetry-sqlite",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = req.url || "";
        if (!url.startsWith("/local-api/")) return next();

        try {
          // GET /local-api/default-prompt — read original characters/ruckus/system_prompt.md
          if (req.method === "GET" && url === "/local-api/default-prompt") {
            const promptPath = path.resolve(__dirname, "..", "..", "characters", "ruckus", "system_prompt.md");
            let prompt = "";
            if (fs.existsSync(promptPath)) {
              const raw = fs.readFileSync(promptPath, "utf-8");
              const m = raw.match(/```text\s*\n([\s\S]*?)\n```/);
              prompt = m ? m[1].trim() : raw.trim();
            }
            sendJson(res, 200, { prompt });
            return;
          }

          const d = getDb();
          const u = new URL(url, "http://localhost");
          const pathname = u.pathname;
          const method = req.method || "GET";

          // GET /local-api/sessions
          if (method === "GET" && pathname === "/local-api/sessions") {
            const rows = d.prepare(`SELECT * FROM sessions ORDER BY started_at DESC LIMIT 100`).all();
            return sendJson(res, 200, { sessions: rows, db_path: DB_PATH, recordings_dir: REC_DIR });
          }

          // POST /local-api/sessions  (create/upsert session)
          if (method === "POST" && pathname === "/local-api/sessions") {
            const body = JSON.parse((await readBody(req)).toString("utf-8"));
            const hw = body.hardware || {};
            const m = body.models || {};
            d.prepare(
              `INSERT OR REPLACE INTO sessions
               (id, started_at, gpu_name, vram_total_mb, vram_used_mb, driver_version, cuda_version,
                brain_model, mouth_model, mouth_epoch, voice, ears_model, turn_head_model,
                sample_rate, frame_samples, system_prompt)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
            ).run(
              body.id,
              body.started_at || Date.now() / 1000,
              hw.gpu_name || "",
              hw.vram_total_mb || 0,
              hw.vram_used_mb || 0,
              hw.driver_version || "",
              hw.cuda_version || "",
              m.brain || "",
              m.mouth || "",
              m.mouth_epoch || "",
              m.voice || "",
              m.ears || "",
              m.turn_head || "",
              body.sample_rate || 24000,
              body.frame_samples || 1920,
              body.system_prompt || ""
            );
            return sendJson(res, 200, { ok: true, id: body.id });
          }

          // Match /local-api/sessions/:id...
          const mSess = pathname.match(/^\/local-api\/sessions\/([a-zA-Z0-9_-]+)(?:\/(.*))?$/);
          if (!mSess) return sendJson(res, 404, { error: "Not found" });
          const sessionId = mSess[1];
          const sub = mSess[2] || "";

          // GET /local-api/sessions/:id
          if (method === "GET" && sub === "") {
            const session = d.prepare(`SELECT * FROM sessions WHERE id = ?`).get(sessionId);
            if (!session) return sendJson(res, 404, { error: "Session not found" });
            const turns = d.prepare(`SELECT * FROM turns WHERE session_id = ? ORDER BY turn_idx ASC`).all(sessionId);
            const events = d.prepare(`SELECT * FROM events WHERE session_id = ? ORDER BY t_ms ASC`).all(sessionId);
            const frames = d.prepare(`SELECT * FROM frames WHERE session_id = ? ORDER BY frame_idx ASC`).all(sessionId);
            return sendJson(res, 200, { session, turns, events, frames });
          }

          // DELETE /local-api/sessions/:id
          if (method === "DELETE" && sub === "") {
            d.prepare(`DELETE FROM frames WHERE session_id = ?`).run(sessionId);
            d.prepare(`DELETE FROM events WHERE session_id = ?`).run(sessionId);
            d.prepare(`DELETE FROM turns WHERE session_id = ?`).run(sessionId);
            d.prepare(`DELETE FROM sessions WHERE id = ?`).run(sessionId);
            const wavPath = path.join(REC_DIR, `${sessionId}.wav`);
            if (fs.existsSync(wavPath)) fs.unlinkSync(wavPath);
            return sendJson(res, 200, { ok: true });
          }

          // POST /local-api/sessions/:id/ingest  (batch frames, events, turns)
          if (method === "POST" && sub === "ingest") {
            const body = JSON.parse((await readBody(req)).toString("utf-8"));
            const frames = Array.isArray(body.frames) ? body.frames : [];
            const events = Array.isArray(body.events) ? body.events : [];
            const turns = Array.isArray(body.turns) ? body.turns : [];

            d.exec("BEGIN");
            try {
              const insFrame = d.prepare(
                `INSERT OR REPLACE INTO frames
                 (session_id, frame_idx, t_ms, step_ms, resample_ms, zipformer_ms, turn_head_ms,
                  mic_rms, asst_rms, mic_floor, agc_gain,
                  is_speaking, in_echo_zone, turn_state, p_listen, p_speak, p_yield, p_backchannel,
                  live_asr, gpu_util_pct, gpu_vram_mb)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
              );
              for (const f of frames) {
                const probs = f.probs || [1, 0, 0, 0];
                insFrame.run(
                  sessionId,
                  f.frame,
                  f.t_ms ?? f.frame * 80,
                  f.ms ?? 0,
                  f.resample_ms ?? 0,
                  f.zipformer_ms ?? 0,
                  f.turn_head_ms ?? 0,
                  f.mic_rms ?? 0,
                  f.asst_rms ?? 0,
                  f.mic_floor ?? 0,
                  f.agc_gain ?? 1,
                  f.is_speaking ? 1 : 0,
                  f.in_echo_zone ? 1 : 0,
                  f.top_tok || "LISTEN",
                  probs[0] ?? 0,
                  probs[1] ?? 0,
                  probs[2] ?? 0,
                  probs[3] ?? 0,
                  f.live_asr || "",
                  f.gpu_util_pct ?? 0,
                  f.gpu_vram_mb ?? 0
                );
              }

              const insEv = d.prepare(
                `INSERT INTO events (session_id, t_ms, frame_idx, event_type, payload_json) VALUES (?, ?, ?, ?, ?)`
              );
              for (const ev of events) {
                insEv.run(sessionId, ev.t_ms ?? 0, ev.frame ?? 0, ev.event || ev.event_type || "unknown", JSON.stringify(ev));
              }

              const upsertTurn = d.prepare(
                `INSERT INTO turns
                 (session_id, turn_idx, trigger_reason, t_user_speech_start_ms, t_user_speech_end_ms, t_trigger_ms,
                  detection_delay_ms, t_asst_audio_start_ms, t_asst_audio_end_ms,
                  asr_ms, asr_audio_ms, brain_ttft_ms, brain_total_ms, mouth_first_clause_ms,
                  mouth_tok_ms, vllm_ttft_ms, vllm_ms, snac_decode_ms, snac_tokens, vllm_tok_per_s,
                  mouth_ttfa_ms, mouth_total_ms,
                  asst_audio_ms, mouth_rtf, e2e_latency_ms, live_asr_at_trigger, user_text, asst_text_raw,
                  asst_text_clean, was_interrupted, interrupted_at_ms, spoken_ms_before_interrupt)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                 ON CONFLICT(session_id, turn_idx) DO UPDATE SET
                  trigger_reason = COALESCE(NULLIF(excluded.trigger_reason, ''), turns.trigger_reason),
                  t_user_speech_start_ms = COALESCE(excluded.t_user_speech_start_ms, turns.t_user_speech_start_ms),
                  t_user_speech_end_ms = COALESCE(excluded.t_user_speech_end_ms, turns.t_user_speech_end_ms),
                  t_trigger_ms = COALESCE(excluded.t_trigger_ms, turns.t_trigger_ms),
                  detection_delay_ms = COALESCE(excluded.detection_delay_ms, turns.detection_delay_ms),
                  t_asst_audio_start_ms = COALESCE(excluded.t_asst_audio_start_ms, turns.t_asst_audio_start_ms),
                  t_asst_audio_end_ms = COALESCE(excluded.t_asst_audio_end_ms, turns.t_asst_audio_end_ms),
                  asr_ms = COALESCE(excluded.asr_ms, turns.asr_ms),
                  asr_audio_ms = COALESCE(excluded.asr_audio_ms, turns.asr_audio_ms),
                  brain_ttft_ms = COALESCE(excluded.brain_ttft_ms, turns.brain_ttft_ms),
                  brain_total_ms = COALESCE(excluded.brain_total_ms, turns.brain_total_ms),
                  mouth_first_clause_ms = COALESCE(excluded.mouth_first_clause_ms, turns.mouth_first_clause_ms),
                  mouth_tok_ms = COALESCE(excluded.mouth_tok_ms, turns.mouth_tok_ms),
                  vllm_ttft_ms = COALESCE(excluded.vllm_ttft_ms, turns.vllm_ttft_ms),
                  vllm_ms = COALESCE(excluded.vllm_ms, turns.vllm_ms),
                  snac_decode_ms = COALESCE(excluded.snac_decode_ms, turns.snac_decode_ms),
                  snac_tokens = COALESCE(excluded.snac_tokens, turns.snac_tokens),
                  vllm_tok_per_s = COALESCE(excluded.vllm_tok_per_s, turns.vllm_tok_per_s),
                  mouth_ttfa_ms = COALESCE(excluded.mouth_ttfa_ms, turns.mouth_ttfa_ms),
                  mouth_total_ms = COALESCE(excluded.mouth_total_ms, turns.mouth_total_ms),
                  asst_audio_ms = COALESCE(excluded.asst_audio_ms, turns.asst_audio_ms),
                  mouth_rtf = COALESCE(excluded.mouth_rtf, turns.mouth_rtf),
                  e2e_latency_ms = COALESCE(excluded.e2e_latency_ms, turns.e2e_latency_ms),
                  live_asr_at_trigger = COALESCE(NULLIF(excluded.live_asr_at_trigger, ''), turns.live_asr_at_trigger),
                  user_text = COALESCE(NULLIF(excluded.user_text, ''), turns.user_text),
                  asst_text_raw = COALESCE(NULLIF(excluded.asst_text_raw, ''), turns.asst_text_raw),
                  asst_text_clean = COALESCE(NULLIF(excluded.asst_text_clean, ''), turns.asst_text_clean),
                  was_interrupted = MAX(turns.was_interrupted, excluded.was_interrupted),
                  interrupted_at_ms = COALESCE(excluded.interrupted_at_ms, turns.interrupted_at_ms),
                  spoken_ms_before_interrupt = COALESCE(excluded.spoken_ms_before_interrupt, turns.spoken_ms_before_interrupt)`
              );
              for (const t of turns) {
                const detDelay =
                  typeof t.t_trigger_ms === "number" && typeof t.t_user_speech_end_ms === "number"
                    ? Math.round((t.t_trigger_ms - t.t_user_speech_end_ms) * 10) / 10
                    : t.detection_delay_ms ?? null;
                upsertTurn.run(
                  sessionId,
                  t.turn_idx,
                  t.trigger_reason ?? "",
                  t.t_user_speech_start_ms ?? null,
                  t.t_user_speech_end_ms ?? null,
                  t.t_trigger_ms ?? null,
                  detDelay,
                  t.t_asst_audio_start_ms ?? null,
                  t.t_asst_audio_end_ms ?? null,
                  t.asr_ms ?? null,
                  t.asr_audio_ms ?? null,
                  t.brain_ttft_ms ?? null,
                  t.brain_total_ms ?? null,
                  t.mouth_first_clause_ms ?? null,
                  t.mouth_tok_ms ?? null,
                  t.vllm_ttft_ms ?? null,
                  t.vllm_ms ?? null,
                  t.snac_decode_ms ?? null,
                  t.snac_tokens ?? null,
                  t.vllm_tok_per_s ?? null,
                  t.mouth_ttfa_ms ?? null,
                  t.mouth_total_ms ?? null,
                  t.asst_audio_ms ?? null,
                  t.mouth_rtf ?? null,
                  t.e2e_latency_ms ?? null,
                  t.live_asr_at_trigger ?? "",
                  t.user_text ?? "",
                  t.asst_text_raw ?? "",
                  t.asst_text_clean ?? "",
                  t.was_interrupted ? 1 : 0,
                  t.interrupted_at_ms ?? null,
                  t.spoken_ms_before_interrupt ?? null
                );
              }
              d.exec("COMMIT");
            } catch (err) {
              d.exec("ROLLBACK");
              throw err;
            }
            recomputeSessionStats(d, sessionId);
            return sendJson(res, 200, { ok: true });
          }

          // POST /local-api/sessions/:id/audio  (raw stereo 24 kHz WAV upload)
          if (method === "POST" && sub === "audio") {
            const buf = await readBody(req);
            const wavName = `${sessionId}.wav`;
            const wavPath = path.join(REC_DIR, wavName);
            fs.writeFileSync(wavPath, buf);
            const durS = Math.max(0, Math.round(((buf.length - 44) / (24000 * 2 * 2)) * 10) / 10);
            d.prepare(`UPDATE sessions SET audio_file = ?, duration_s = ?, ended_at = ? WHERE id = ?`).run(
              wavName,
              durS,
              Date.now() / 1000,
              sessionId
            );
            recomputeSessionStats(d, sessionId);
            return sendJson(res, 200, { ok: true, audio_file: wavName, bytes: buf.length, duration_s: durS });
          }

          // GET /local-api/sessions/:id/audio.wav
          if (method === "GET" && sub === "audio.wav") {
            const wavPath = path.join(REC_DIR, `${sessionId}.wav`);
            if (!fs.existsSync(wavPath)) return sendJson(res, 404, { error: "Audio not found" });
            const stat = fs.statSync(wavPath);
            const range = req.headers.range;
            res.setHeader("Content-Type", "audio/wav");
            res.setHeader("Accept-Ranges", "bytes");
            if (range) {
              const parts = range.replace(/bytes=/, "").split("-");
              const start = parseInt(parts[0], 10);
              const end = parts[1] ? parseInt(parts[1], 10) : stat.size - 1;
              res.statusCode = 206;
              res.setHeader("Content-Range", `bytes ${start}-${end}/${stat.size}`);
              res.setHeader("Content-Length", end - start + 1);
              fs.createReadStream(wavPath, { start, end }).pipe(res);
            } else {
              res.statusCode = 200;
              res.setHeader("Content-Length", stat.size);
              fs.createReadStream(wavPath).pipe(res);
            }
            return;
          }

          // POST /local-api/sessions/:id/turns/:turnIdx/approve  (1=good, -1=bad, null=unmarked)
          const mApp = sub.match(/^turns\/(\d+)\/approve$/);
          if (method === "POST" && mApp) {
            const turnIdx = parseInt(mApp[1], 10);
            const body = JSON.parse((await readBody(req)).toString("utf-8"));
            const val = body.approved === 1 ? 1 : body.approved === -1 ? -1 : null;
            d.prepare(
              `INSERT INTO turns (session_id, turn_idx, approved)
               VALUES (?, ?, ?)
               ON CONFLICT(session_id, turn_idx) DO UPDATE SET approved = excluded.approved`
            ).run(sessionId, turnIdx, val);
            return sendJson(res, 200, { ok: true, approved: val });
          }

          // POST /local-api/sessions/:id/turns/:turnIdx/reward
          const mRew = sub.match(/^turns\/(\d+)\/reward$/);
          if (method === "POST" && mRew) {
            const turnIdx = parseInt(mRew[1], 10);
            const body = JSON.parse((await readBody(req)).toString("utf-8"));
            d.prepare(`UPDATE turns SET reward = ?, notes = COALESCE(?, notes) WHERE session_id = ? AND turn_idx = ?`).run(
              Number(body.reward || 0),
              body.notes ?? null,
              sessionId,
              turnIdx
            );
            return sendJson(res, 200, { ok: true });
          }

          // GET /local-api/sessions/:id/export.jsonl  (full RL trajectory export)
          if (method === "GET" && sub === "export.jsonl") {
            const session = d.prepare(`SELECT * FROM sessions WHERE id = ?`).get(sessionId);
            const turns = d.prepare(`SELECT * FROM turns WHERE session_id = ? ORDER BY turn_idx ASC`).all(sessionId);
            const events = d.prepare(`SELECT * FROM events WHERE session_id = ? ORDER BY t_ms ASC`).all(sessionId);
            const frames = d.prepare(`SELECT * FROM frames WHERE session_id = ? ORDER BY frame_idx ASC`).all(sessionId);
            const lines = [
              JSON.stringify({ record_type: "session", ...session, audio_abs_path: path.join(REC_DIR, `${sessionId}.wav`) }),
              ...turns.map((t) => JSON.stringify({ record_type: "turn", ...t })),
              ...events.map((e) => JSON.stringify({ record_type: "event", ...e })),
              ...frames.map((f) => JSON.stringify({ record_type: "frame", ...f })),
            ];
            res.statusCode = 200;
            res.setHeader("Content-Type", "application/x-ndjson");
            res.setHeader("Content-Disposition", `attachment; filename="prosody_rl_${sessionId}.jsonl"`);
            res.end(lines.join("\n") + "\n");
            return;
          }

          return sendJson(res, 404, { error: "Unknown endpoint" });
        } catch (err) {
          console.error("[telemetryPlugin]", err);
          return sendJson(res, 500, { error: String(err) });
        }
      });
    },
  };
}
