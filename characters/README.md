# Characters — High-Precision Data Collection & Curation Pipeline

Each character lives in `characters/<name>/` (tracked in git) with its source `urls.txt`. Raw audio, Demucs vocals, transcripts, and sliced clips live under `data/` (gitignored).

Example: [`characters/ruckus/urls.txt`](ruckus/urls.txt)

---

## Philosophy: Precision Over Recall

For Orpheus-3B prosody fine-tuning, **20–25 minutes of 100% pure target character** beats **40 minutes with 5% other-speaker bleed** every time. Any leaked voice from another character causes voice drift. This pipeline is designed to isolate vocals first, score every clip acoustically against verified reference clips, and keep only the high-confidence band with ~0% false positives.

---

## Pipeline

### 1. Download Raw Audio (No Post-Processing)
Download best available original audio (`bestaudio[vcodec=none]`, no re-encoding) into `data/raw/audio/` from `characters/<name>/urls.txt` using `yt-dlp`.

### 2. Separate Vocals First (Demucs)
Run `htdemucs --two-stems=vocals` on the raw audio files **before** voice matching so TV background music, radio songs, and sound effects don't confuse speaker embeddings or leak into Orpheus-3B.

### 3. Transcribe + Diarize with Word-Level Timestamps
Run each audio file through **ElevenLabs Scribe v3** (`elevenlabs/scribe-v3` via OpenRouter `/api/v1/audio/transcriptions`) with:
- `diarize: true` (speaker labels per word)
- `timestamp_granularities: ["word", "segment"]`
- Audio event tags preserved (`[laughs]`, `[grunting]`, `[screams]`, etc.)

Save raw responses (`data/raw/transcripts/<id>.json`) and grouped speaker turns (`data/raw/transcripts/<id>.speakers.json`).

### 4. Slice Vocal Clips by Turn, Map Orpheus Tags & Deduplicate
Run [`scripts/slice_speakers.py`](../scripts/slice_speakers.py):
- Slices Demucs-cleaned vocals into 24 kHz mono WAVs (`data/processed/clips/`) with clamped 150 ms padding — preserving natural pauses, breaths, and comedic beats without overlapping neighboring speakers.
- Splits turns longer than 20s at natural sentence/pause boundaries.
- Maps Scribe vocal events to Orpheus-3B native tags (`[laughs]` → `<laugh>`, `[grunting]` → `<groan>`, etc.) and strips non-vocal tags (`[gentle music]`).
- Deduplicates across compilation videos by normalized transcript text (exact match for short clips, `>= 0.80` similarity for 6+ words).

### 5. Acoustic Voiceprint Scoring (`wespeaker-voxceleb-resnet34-LM`)
Manually verify ~10–15 clean reference clips of the target character, then run [`scripts/score_voiceprint.py`](../scripts/score_voiceprint.py):
- Computes 256-dim speaker embeddings using **`pyannote/wespeaker-voxceleb-resnet34-LM`** locally (fast on Apple Silicon MPS / CUDA, $0 API cost).
- Builds a target-character voiceprint centroid from the verified reference clips.
- Scores every vocal clip by **cosine similarity** to the centroid (purely acoustic — unaffected by show dialogue or context).
- Saves tracked voiceprint artifacts into `characters/<name>/voiceprint/`:
  - `voiceprint_centroid.npy` (256-dim normalized speaker embedding)
  - `voiceprint_summary.json` (reference stats, score distribution, threshold counts/minutes)
  - `score_histogram.png` (cosine similarity histogram with keep/drop bands)
  - `spectrogram_references.png` (Demucs-cleaned reference waveforms & 0–8 kHz spectrograms)
- Splits clips into three bands:
  - **High confidence** (`>= threshold`, e.g. `0.65–0.70`) → `data/processed/ruckus/` (pure target voice)
  - **Low confidence** (`< low_threshold`, e.g. `0.45`) → `data/processed/other/` (auto-dropped)
  - **Borderline band** → optional quick spot-check in [`scripts/review_clips.py`](../scripts/review_clips.py) sorted by similarity score

### 6. Spot-Check Cutoff & Prep SNAC Dataset
Spot-check 10–15 clips right around the high-confidence cutoff to verify 0% bleed from other characters, then feed `data/processed/ruckus/` directly into Orpheus-3B dataset prep (no `--demucs` needed since vocals are already separated):

```bash
python scripts/prep_dataset.py \
  --input-dir data/processed/ruckus \
  --output-dir data/ruckus_snac \
  --speaker ruckus \
  --skip-asr \
  --val-count 20
```
