export const TARGET_SR = 24000;
export const FRAME_SAMPLES = 1920; // 80 ms @ 24 kHz

export const WORKLET_CODE = `
class DuplexProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.inRate = sampleRate;
    this.ratio = this.inRate / ${TARGET_SR};
    this.inPhase = 0;
    this.inAcc = new Float32Array(${FRAME_SAMPLES} * 4);
    this.inAccLen = 0;
    this.outQueue = [];
    this.outCur = null;
    this.outPos = 0;
    this.outPrimed = false;
    this.idleCallbacks = 0;
    this.jitterTarget = 1; // 80 ms initial jitter buffer (safe with single-pass Orpheus)
    this.outHist = [0, 0]; // 2-sample history for 4-tap Catmull-Rom cubic upsampling (no aliasing/boundary clicks)
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === 'clear') {
        this.outQueue = [];
        this.outCur = null;
        this.outPos = 0;
        this.outPrimed = false;
        this.idleCallbacks = 0;
        this.outHist = [0, 0];
        return;
      }
      const chunk24k = new Float32Array(e.data);
      let energy = 0;
      for (let i = 0; i < chunk24k.length; i += 16) energy += Math.abs(chunk24k[i]);
      const isSilent = energy < 1e-4;
      if (isSilent && !this.outPrimed && this.outQueue.length === 0) {
        return;
      }
      let up;
      if (Math.abs(this.ratio - 1.0) < 1e-4) {
        up = chunk24k;
      } else {
        const n = chunk24k.length;
        const outLen = Math.round(n * this.ratio);
        up = new Float32Array(outLen);
        const h0 = this.outHist[0];
        const h1 = this.outHist[1];
        const sampleAt = (idx) => {
          if (idx === -2) return h0;
          if (idx === -1) return h1;
          if (idx < 0) return h0;
          if (idx >= n) return chunk24k[n - 1];
          return chunk24k[idx];
        };
        for (let i = 0; i < outLen; i++) {
          const src = i / this.ratio;
          const i0 = Math.floor(src);
          const t = src - i0;
          const y0 = sampleAt(i0 - 1);
          const y1 = sampleAt(i0);
          const y2 = sampleAt(i0 + 1);
          const y3 = sampleAt(i0 + 2);
          // 4-tap Catmull-Rom cubic spline (eliminates linear-interp high-freq imaging static)
          const t2 = t * t;
          const t3 = t2 * t;
          up[i] = 0.5 * (
            (2 * y1) +
            (-y0 + y2) * t +
            (2 * y0 - 5 * y1 + 4 * y2 - y3) * t2 +
            (-y0 + 3 * y1 - 3 * y2 + y3) * t3
          );
        }
        if (n >= 2) {
          this.outHist[0] = chunk24k[n - 2];
          this.outHist[1] = chunk24k[n - 1];
        } else if (n === 1) {
          this.outHist[0] = this.outHist[1];
          this.outHist[1] = chunk24k[0];
        }
      }
      if (this.outQueue.length > 30) this.outQueue.shift();
      this.outQueue.push(up);
      if (!this.outPrimed && this.outQueue.length >= this.jitterTarget) {
        this.outPrimed = true;
        this.idleCallbacks = 0;
      }
    };
  }

  process(inputs, outputs) {
    const input = inputs[0]?.[0];
    const output = outputs[0]?.[0];

    if (input && input.length > 0) {
      if (Math.abs(this.ratio - 1.0) < 1e-4) {
        for (let i = 0; i < input.length; i++) {
          this.inAcc[this.inAccLen++] = input[i];
        }
      } else {
        let pos = this.inPhase;
        while (pos < input.length - 1) {
          const i0 = Math.floor(pos);
          const frac = pos - i0;
          this.inAcc[this.inAccLen++] = input[i0] * (1 - frac) + input[i0 + 1] * frac;
          pos += this.ratio;
        }
        this.inPhase = pos - input.length;
        if (this.inPhase < 0) this.inPhase = 0;
      }

      while (this.inAccLen >= ${FRAME_SAMPLES}) {
        const frame = this.inAcc.slice(0, ${FRAME_SAMPLES});
        this.inAcc.copyWithin(0, ${FRAME_SAMPLES}, this.inAccLen);
        this.inAccLen -= ${FRAME_SAMPLES};
        this.port.postMessage({ frame: frame.buffer, q: this.outQueue.length }, [frame.buffer]);
      }
    }

    if (output) {
      if (!this.outPrimed) {
        output.fill(0);
      } else {
        for (let i = 0; i < output.length; i++) {
          if (!this.outCur || this.outPos >= this.outCur.length) {
            this.outCur = this.outQueue.shift() || null;
            this.outPos = 0;
            if (!this.outCur) {
              this.idleCallbacks++;
              // Only re-enter prebuffer after ~400ms of empty queue (true end of turn)
              if (this.idleCallbacks > 75) {
                this.outPrimed = false;
                this.idleCallbacks = 0;
              }
              for (let j = i; j < output.length; j++) output[j] = 0;
              break;
            }
            this.idleCallbacks = 0;
          }
          output[i] = this.outCur[this.outPos++];
        }
      }
    }
    return true;
  }
}
registerProcessor('duplex-processor', DuplexProcessor);
`;
