import { FRAME_SAMPLES, TARGET_SR } from "./worklet";

/**
 * Captures lossless sample-aligned 24 kHz Stereo PCM:
 *   Channel 0 (Left)  = Original user mic frame sent to server
 *   Channel 1 (Right) = Original assistant output frame returned by server
 */
export class StereoDuplexRecorder {
  private userFrames: Float32Array[] = [];
  private asstFrames: Float32Array[] = [];

  reset(): void {
    this.userFrames = [];
    this.asstFrames = [];
  }

  pushUserFrame(frame: Float32Array): void {
    this.userFrames.push(new Float32Array(frame));
  }

  pushAsstFrame(frame: Float32Array): void {
    this.asstFrames.push(new Float32Array(frame));
  }

  get frameCount(): number {
    return Math.max(this.userFrames.length, this.asstFrames.length);
  }

  get durationSeconds(): number {
    return (this.frameCount * FRAME_SAMPLES) / TARGET_SR;
  }

  encodeWav(): Blob {
    const nFrames = this.frameCount;
    const totalSamples = nFrames * FRAME_SAMPLES;
    const numChannels = 2;
    const dataBytes = totalSamples * numChannels * 2; // 16-bit stereo
    const buf = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buf);

    const writeStr = (off: number, s: string) => {
      for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + dataBytes, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, numChannels, true);
    view.setUint32(24, TARGET_SR, true);
    view.setUint32(28, TARGET_SR * numChannels * 2, true);
    view.setUint16(32, numChannels * 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, dataBytes, true);

    const pcm = new Int16Array(buf, 44);
    let idx = 0;
    for (let f = 0; f < nFrames; f++) {
      const u = this.userFrames[f];
      const a = this.asstFrames[f];
      for (let i = 0; i < FRAME_SAMPLES; i++) {
        const uv = u ? u[i] : 0;
        const av = a ? a[i] : 0;
        pcm[idx++] = Math.max(-32768, Math.min(32767, Math.round(uv * 32767)));
        pcm[idx++] = Math.max(-32768, Math.min(32767, Math.round(av * 32767)));
      }
    }
    return new Blob([buf], { type: "audio/wav" });
  }
}
