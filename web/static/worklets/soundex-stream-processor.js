class SoundExStreamProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.channels = 2;
    this.sourceRate = 48000;
    this.capacity = 65536; // frames per ring
    this.dryRing = new Float32Array(this.capacity * 2);
    this.wetRing = new Float32Array(this.capacity * 2);
    this.writeFrame = 0;
    this.readFrame = 0;
    this.fracPos = 0;
    this.availableFrames = 0;
    this.startedPlayback = false;
    this.prebufferFrames = 2048; // ~42 ms jitter cushion cleanly isolated inside WebAudio sink
    this.mode = 'wet';
    this.targetMode = 'wet';
    this.fadeRemain = 0;
    this.fadeLength = 64;
    this.underruns = 0;
    this.reportTick = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      if (msg.type === 'config') {
        this.channels = Math.max(1, Math.min(2, msg.channels || 2));
        this.sourceRate = msg.sourceSampleRate || 48000;
        this.resetRings();
      } else if (msg.type === 'reset') {
        this.resetRings();
      } else if (msg.type === 'mode') {
        if (msg.mode && msg.mode !== this.targetMode) {
          this.targetMode = msg.mode;
          this.fadeRemain = this.fadeLength;
        }
      } else if (msg.type === 'samples') {
        const dry = msg.dry;
        const wet = msg.wet;
        if (!(dry instanceof Float32Array) || !(wet instanceof Float32Array)) return;
        const frames = Math.floor(Math.min(dry.length, wet.length) / this.channels);
        for (let i = 0; i < frames; i++) {
          if (this.availableFrames >= this.capacity - 1) {
            this.readFrame = (this.readFrame + 1) % this.capacity;
            this.availableFrames--;
          }
          const srcBase = i * this.channels;
          const dstBase = this.writeFrame * 2;
          const dL = dry[srcBase] || 0;
          const dR = this.channels === 2 ? (dry[srcBase + 1] || 0) : dL;
          const wL = wet[srcBase] || 0;
          const wR = this.channels === 2 ? (wet[srcBase + 1] || 0) : wL;
          this.dryRing[dstBase] = dL;
          this.dryRing[dstBase + 1] = dR;
          this.wetRing[dstBase] = wL;
          this.wetRing[dstBase + 1] = wR;
          this.writeFrame = (this.writeFrame + 1) % this.capacity;
          this.availableFrames++;
        }
      }
    };
  }

  resetRings() {
    this.writeFrame = 0;
    this.readFrame = 0;
    this.fracPos = 0;
    this.availableFrames = 0;
    this.startedPlayback = false;
    this.dryRing.fill(0);
    this.wetRing.fill(0);
  }

  pickModeSample(mode, d, w) {
    if (mode === 'dry') return d;
    if (mode === 'delta') return w - d;
    return w;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out[1] || out[0];
    const n = outL.length;

    if (!this.startedPlayback) {
      if (this.availableFrames < this.prebufferFrames) {
        outL.fill(0);
        if (out[1]) outR.fill(0);
        return true;
      }
      this.startedPlayback = true;
    }

    const rateStep = this.sourceRate / sampleRate;
    for (let i = 0; i < n; i++) {
      if (this.availableFrames < 2) {
        outL[i] = 0;
        if (out[1]) outR[i] = 0;
        if (i === 0) this.underruns++;
        this.startedPlayback = false;
        continue;
      }

      const f0 = this.readFrame;
      const f1 = (this.readFrame + 1) % this.capacity;
      const alpha = this.fracPos;
      const inv = 1 - alpha;

      const dL = this.dryRing[f0 * 2] * inv + this.dryRing[f1 * 2] * alpha;
      const dR = this.dryRing[f0 * 2 + 1] * inv + this.dryRing[f1 * 2 + 1] * alpha;
      const wL = this.wetRing[f0 * 2] * inv + this.wetRing[f1 * 2] * alpha;
      const wR = this.wetRing[f0 * 2 + 1] * inv + this.wetRing[f1 * 2 + 1] * alpha;

      let l = this.pickModeSample(this.targetMode, dL, wL);
      let r = this.pickModeSample(this.targetMode, dR, wR);

      if (this.fadeRemain > 0) {
        const t = 1 - this.fadeRemain / this.fadeLength;
        const prevL = this.pickModeSample(this.mode, dL, wL);
        const prevR = this.pickModeSample(this.mode, dR, wR);
        l = prevL * (1 - t) + l * t;
        r = prevR * (1 - t) + r * t;
        this.fadeRemain--;
        if (this.fadeRemain === 0) this.mode = this.targetMode;
      }

      outL[i] = l;
      if (out[1]) outR[i] = r;

      this.fracPos += rateStep;
      const advance = Math.floor(this.fracPos);
      if (advance > 0) {
        this.fracPos -= advance;
        const step = Math.min(advance, this.availableFrames);
        this.readFrame = (this.readFrame + step) % this.capacity;
        this.availableFrames -= step;
      }
    }

    if (++this.reportTick >= 16) {
      this.reportTick = 0;
      this.port.postMessage({
        type: 'stats',
        bufferedFrames: this.availableFrames,
        underruns: this.underruns
      });
    }
    return true;
  }
}

registerProcessor('soundex-stream-processor', SoundExStreamProcessor);
