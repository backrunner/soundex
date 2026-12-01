<script lang="ts">
  import { onMount } from 'svelte';
  import { dbfsToRgb } from '#lib/colormap.js';
  import { observeCardVisibility } from '#lib/visibility.js';

  interface Props {
    drySpectrumDb: number[];
    wetSpectrumDb: number[];
    sampleRate: number;
    cutoffHz: number;
    drySideMidDb: number | null;
    wetSideMidDb: number | null;
    updateSeq: number;
  }

  let {
    drySpectrumDb,
    wetSpectrumDb,
    sampleRate,
    cutoffHz,
    drySideMidDb,
    wetSideMidDb,
    updateSeq
  }: Props = $props();

  let cardEl = $state<HTMLDivElement | null>(null);
  let specCanvas = $state<HTMLCanvasElement | null>(null);
  let waterfallCanvas = $state<HTMLCanvasElement | null>(null);
  let isVisible = $state(true);
  let rafId = 0;

  const WF_COLS = 220;
  const WF_ROWS = 72;
  let dryStrip: ImageData | null = null;
  let wetStrip: ImageData | null = null;
  let offscreenDry: HTMLCanvasElement | null = null;
  let offscreenWet: HTMLCanvasElement | null = null;
  let lastPushedSeq = -1;

  function ensureWaterfallBuffers() {
    if (typeof document === 'undefined' || (dryStrip && wetStrip)) return;
    offscreenDry = document.createElement('canvas');
    offscreenDry.width = WF_COLS;
    offscreenDry.height = WF_ROWS;
    offscreenWet = document.createElement('canvas');
    offscreenWet.width = WF_COLS;
    offscreenWet.height = WF_ROWS;
    const ctxD = offscreenDry.getContext('2d');
    const ctxW = offscreenWet.getContext('2d');
    if (ctxD && ctxW) {
      dryStrip = ctxD.createImageData(WF_COLS, WF_ROWS);
      wetStrip = ctxW.createImageData(WF_COLS, WF_ROWS);
    }
  }

  function pushWaterfallColumn(dry: number[], wet: number[], sr: number) {
    ensureWaterfallBuffers();
    if (!dryStrip || !wetStrip || dry.length === 0 || wet.length === 0) return;

    const shiftCopy = (buf: Uint8ClampedArray) => {
      for (let r = 0; r < WF_ROWS; r++) {
        const rowStart = r * WF_COLS * 4;
        buf.copyWithin(rowStart, rowStart + 4, rowStart + WF_COLS * 4);
      }
    };
    shiftCopy(dryStrip.data);
    shiftCopy(wetStrip.data);

    const nyquist = Math.max(1000, sr / 2);
    const minHz = 40;
    const ratio = nyquist / minHz;
    const bins = dry.length;

    for (let r = 0; r < WF_ROWS; r++) {
      // Top row (r=0) = Nyquist, bottom row (WF_ROWS-1) = 40 Hz
      const frac = 1 - r / (WF_ROWS - 1);
      const hz = minHz * Math.pow(ratio, frac);
      const bin = Math.min(bins - 1, Math.max(0, Math.round((hz / nyquist) * (bins - 1))));

      const offset = (r * WF_COLS + (WF_COLS - 1)) * 4;
      const [dr, dg, db] = dbfsToRgb(dry[bin] ?? -100, -96, -6);
      dryStrip.data[offset] = dr;
      dryStrip.data[offset + 1] = dg;
      dryStrip.data[offset + 2] = db;
      dryStrip.data[offset + 3] = 255;

      const [wr, wg, wb] = dbfsToRgb(wet[bin] ?? -100, -96, -6);
      wetStrip.data[offset] = wr;
      wetStrip.data[offset + 1] = wg;
      wetStrip.data[offset + 2] = wb;
      wetStrip.data[offset + 3] = 255;
    }
  }

  function freqToX(hz: number, padL: number, plotW: number, nyquist: number): number {
    const minHz = 30;
    const clamped = Math.max(minHz, Math.min(nyquist, hz));
    return padL + (Math.log10(clamped / minHz) / Math.log10(nyquist / minHz)) * plotW;
  }

  function dbToY(db: number, padT: number, plotH: number): number {
    const clamped = Math.max(-100, Math.min(0, db));
    return padT + ((0 - clamped) / 100) * plotH;
  }

  function drawFrames() {
    rafId = 0;
    if (!isVisible) return;

    if (specCanvas) {
      const ctx = specCanvas.getContext('2d');
      if (ctx) {
        const w = specCanvas.width;
        const h = specCanvas.height;
        const padL = 46;
        const padR = 16;
        const padT = 18;
        const padB = 26;
        const plotW = w - padL - padR;
        const plotH = h - padT - padB;
        const nyquist = Math.max(1000, sampleRate / 2);

        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = '#09111f';
        ctx.fillRect(0, 0, w, h);

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
        ctx.lineWidth = 1;
        ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = '#94a3b8';

        for (const db of [-20, -40, -60, -80, -100]) {
          const y = dbToY(db, padT, plotH);
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + plotW, y);
          ctx.stroke();
          ctx.fillText(`${db}`, 6, y + 4);
        }

        const ticks = [50, 100, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 22000];
        for (const hz of ticks) {
          if (hz > nyquist) continue;
          const x = freqToX(hz, padL, plotW, nyquist);
          ctx.beginPath();
          ctx.moveTo(x, padT);
          ctx.lineTo(x, padT + plotH);
          ctx.stroke();
          const label = hz >= 1000 ? `${hz / 1000}k` : `${hz}`;
          ctx.fillText(label, x - 9, h - 7);
        }

        if (cutoffHz > 500 && cutoffHz < nyquist) {
          const cx = freqToX(cutoffHz, padL, plotW, nyquist);
          ctx.save();
          ctx.strokeStyle = '#38bdf8';
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(cx, padT);
          ctx.lineTo(cx, padT + plotH);
          ctx.stroke();
          ctx.fillStyle = '#7dd3fc';
          ctx.fillText(`Cutoff ${(cutoffHz / 1000).toFixed(1)}k`, Math.min(cx + 5, w - 95), padT + 13);
          ctx.restore();
        }

        if (drySpectrumDb.length > 2 && wetSpectrumDb.length === drySpectrumDb.length) {
          const bins = drySpectrumDb.length;
          const df = nyquist / (bins - 1);

          // Shaded restoration gain area (Wet > Dry)
          ctx.beginPath();
          for (let k = 1; k < bins; k++) {
            const x = freqToX(k * df, padL, plotW, nyquist);
            const yWet = dbToY(wetSpectrumDb[k], padT, plotH);
            if (k === 1) ctx.moveTo(x, yWet);
            else ctx.lineTo(x, yWet);
          }
          for (let k = bins - 1; k >= 1; k--) {
            const x = freqToX(k * df, padL, plotW, nyquist);
            const yDry = dbToY(Math.min(wetSpectrumDb[k], drySpectrumDb[k]), padT, plotH);
            ctx.lineTo(x, yDry);
          }
          ctx.closePath();
          ctx.fillStyle = 'rgba(34, 211, 238, 0.2)';
          ctx.fill();

          // Before (Dry) curve
          ctx.beginPath();
          for (let k = 1; k < bins; k++) {
            const x = freqToX(k * df, padL, plotW, nyquist);
            const y = dbToY(drySpectrumDb[k], padT, plotH);
            if (k === 1) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 1.75;
          ctx.stroke();

          // After (Wet) curve
          ctx.beginPath();
          for (let k = 1; k < bins; k++) {
            const x = freqToX(k * df, padL, plotW, nyquist);
            const y = dbToY(wetSpectrumDb[k], padT, plotH);
            if (k === 1) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.strokeStyle = '#22d3ee';
          ctx.lineWidth = 2.2;
          ctx.stroke();
        }
      }
    }

    if (waterfallCanvas && dryStrip && wetStrip && offscreenDry && offscreenWet) {
      const ctx = waterfallCanvas.getContext('2d');
      const ctxD = offscreenDry.getContext('2d');
      const ctxW = offscreenWet.getContext('2d');
      if (ctx && ctxD && ctxW) {
        ctxD.putImageData(dryStrip, 0, 0);
        ctxW.putImageData(wetStrip, 0, 0);

        const w = waterfallCanvas.width;
        const h = waterfallCanvas.height;
        const halfW = Math.floor((w - 12) / 2);
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = '#09111f';
        ctx.fillRect(0, 0, w, h);

        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(offscreenDry, 0, 18, halfW, h - 22);
        ctx.drawImage(offscreenWet, halfW + 12, 18, halfW, h - 22);

        ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('BEFORE (DRY)', 4, 13);
        ctx.fillStyle = '#22d3ee';
        ctx.fillText('AFTER (WET)', halfW + 16, 13);
      }
    }
  }

  $effect(() => {
    if (updateSeq !== lastPushedSeq) {
      lastPushedSeq = updateSeq;
      pushWaterfallColumn(drySpectrumDb, wetSpectrumDb, sampleRate);
    }
    if (isVisible && rafId === 0) {
      rafId = requestAnimationFrame(drawFrames);
    }
  });

  onMount(() => {
    const cleanup = cardEl
      ? observeCardVisibility(cardEl, (vis) => {
          isVisible = vis;
          if (!vis && rafId !== 0) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          } else if (vis && rafId === 0) {
            rafId = requestAnimationFrame(drawFrames);
          }
        })
      : () => {};

    return () => {
      cleanup();
      if (rafId !== 0) cancelAnimationFrame(rafId);
    };
  });
</script>

<div bind:this={cardEl} class="sx-card viz-card">
  <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
    <div>
      <h3 class="text-sm font-semibold">Live Spectrum Analyzer (Before / After PCM dBFS)</h3>
      <p class="text-xs text-[var(--sx-muted)]">
        256-pt Hann FFT aligned at processor latency (Amber = Dry Input, Cyan = Restored Wet, Fill = Added Harmonics/Stereo)
      </p>
    </div>
    <div class="flex flex-wrap gap-2">
      {#if drySideMidDb !== null && wetSideMidDb !== null}
        <span class="sx-pill sx-mono">
          8–14 kHz S/M: {drySideMidDb.toFixed(1)} → {wetSideMidDb.toFixed(1)} dB
        </span>
      {/if}
      <span class="sx-pill sx-mono">
        Cutoff: {cutoffHz > 0 ? `${(cutoffHz / 1000).toFixed(2)} kHz` : '—'}
      </span>
    </div>
  </div>

  <canvas
    bind:this={specCanvas}
    width={720}
    height={240}
    class="w-full rounded-md border border-[var(--sx-border)]"
    aria-label="Real-time Before and After frequency spectrum plot"
  ></canvas>

  <canvas
    bind:this={waterfallCanvas}
    width={720}
    height={150}
    class="mt-2.5 w-full rounded-md border border-[var(--sx-border)]"
    aria-label="Scrolling Before and After dual spectrogram waterfall"
  ></canvas>
</div>
