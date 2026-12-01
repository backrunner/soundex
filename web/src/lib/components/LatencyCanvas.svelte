<script lang="ts">
  import { onMount } from 'svelte';
  import type { StreamTelemetry } from '#lib/types.js';
  import { observeCardVisibility } from '#lib/visibility.js';

  interface Props {
    telemetry: StreamTelemetry | null;
    updateSeq: number;
  }

  let { telemetry, updateSeq }: Props = $props();

  interface LatencySample {
    workerLastMs: number;
    workerP99Ms: number;
    workerMaxMs: number;
    callbackMs: number;
  }

  const MAX_HISTORY = 160;
  let history: LatencySample[] = [];
  let lastSeq = -1;
  let cardEl = $state<HTMLDivElement | null>(null);
  let canvas = $state<HTMLCanvasElement | null>(null);
  let isVisible = $state(true);
  let rafId = 0;

  function drawChart() {
    rafId = 0;
    if (!isVisible || !canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const padL = 44;
    const padR = 14;
    const padT = 18;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxY = 6.0;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#09111f';
    ctx.fillRect(0, 0, w, h);

    const valToY = (ms: number) =>
      padT + (1 - Math.max(0, Math.min(maxY, ms)) / maxY) * plotH;

    ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.fillStyle = '#94a3b8';
    ctx.lineWidth = 1;

    for (const ms of [0, 1, 2, 3, 4, 5, 6]) {
      const y = valToY(ms);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(`${ms}ms`, 4, y + 4);
    }

    const periodMs = telemetry?.hop_period_ms ?? 2.667;
    const yPeriod = valToY(periodMs);
    ctx.save();
    ctx.strokeStyle = '#10b981';
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yPeriod);
    ctx.lineTo(padL + plotW, yPeriod);
    ctx.stroke();
    ctx.fillStyle = '#34d399';
    ctx.fillText(`Hop Period ${periodMs.toFixed(2)} ms`, padL + 6, yPeriod - 5);
    ctx.restore();

    const yCap = valToY(5.0);
    ctx.save();
    ctx.strokeStyle = '#ef4444';
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yCap);
    ctx.lineTo(padL + plotW, yCap);
    ctx.stroke();
    ctx.fillStyle = '#fca5a5';
    ctx.fillText('Experimental Compute Cap (5.00 ms)', padL + 6, yCap - 5);
    ctx.restore();

    if (history.length > 1) {
      const plotSeries = (pick: (s: LatencySample) => number, color: string, width: number) => {
        ctx.beginPath();
        for (let i = 0; i < history.length; i++) {
          const x = padL + (i / (MAX_HISTORY - 1)) * plotW;
          const y = valToY(pick(history[i]));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.stroke();
      };

      plotSeries((s) => s.workerMaxMs, 'rgba(245, 158, 11, 0.75)', 1.35);
      plotSeries((s) => s.workerP99Ms, '#a78bfa', 1.65);
      plotSeries((s) => s.workerLastMs, '#22d3ee', 2.2);
    }
  }

  $effect(() => {
    if (telemetry && updateSeq !== lastSeq) {
      lastSeq = updateSeq;
      if (updateSeq <= 1) history = [];
      history.push({
        workerLastMs: telemetry.worker_last_ms,
        workerP99Ms: telemetry.worker_p99_ms,
        workerMaxMs: telemetry.worker_max_ms,
        callbackMs: telemetry.callback_last_us / 1000
      });
      if (history.length > MAX_HISTORY) history.shift();
    }
    if (isVisible && rafId === 0) {
      rafId = requestAnimationFrame(drawChart);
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
            rafId = requestAnimationFrame(drawChart);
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
      <h3 class="text-sm font-semibold">Real-Time Compute & Deadline Chart</h3>
      <p class="text-xs text-[var(--sx-muted)]">
        Cyan = Worker Last Hop, Violet = Worker P99 Bound, Amber = Peak Worker Compute (Fixed 256-frame buffer excluded from compute gate)
      </p>
    </div>
    {#if telemetry}
      <div class="flex flex-wrap gap-1.5">
        <span class={`sx-pill ${telemetry.experimental_compute_ok ? 'sx-pill-good' : 'sx-pill-danger'}`}>
          Compute &lt; 5 ms: {telemetry.experimental_compute_ok ? 'PASS' : 'OVER'}
        </span>
        <span class={`sx-pill ${telemetry.enhancement_availability_met ? 'sx-pill-good' : 'sx-pill-warn'}`}>
          Availability: {telemetry.enhancement_availability_met ? 'LIVE' : 'WARMING/DRY'}
        </span>
      </div>
    {/if}
  </div>

  <canvas
    bind:this={canvas}
    width={720}
    height={200}
    class="w-full rounded-md border border-[var(--sx-border)]"
    aria-label="Real-time worker processing latency chart"
  ></canvas>

  <div class="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3 lg:grid-cols-6">
    <div class="rounded-md border border-[var(--sx-border)] p-2">
      <div class="text-[var(--sx-muted)]">Worker Last</div>
      <div class="sx-mono text-sm font-semibold">
        {telemetry ? `${telemetry.worker_last_ms.toFixed(3)} ms` : '—'}
      </div>
    </div>
    <div class="rounded-md border border-[var(--sx-border)] p-2">
      <div class="text-[var(--sx-muted)]">Worker P99 / Max</div>
      <div class="sx-mono text-sm font-semibold">
        {telemetry
          ? `${telemetry.worker_p99_ms.toFixed(2)} / ${telemetry.worker_max_ms.toFixed(2)} ms`
          : '—'}
      </div>
    </div>
    <div class="rounded-md border border-[var(--sx-border)] p-2">
      <div class="text-[var(--sx-muted)]">Callback Last / Max</div>
      <div class="sx-mono text-sm font-semibold">
        {telemetry
          ? `${telemetry.callback_last_us.toFixed(1)} / ${telemetry.callback_max_us.toFixed(1)} us`
          : '—'}
      </div>
    </div>
    <div class="rounded-md border border-[var(--sx-border)] p-2">
      <div class="text-[var(--sx-muted)]">Fixed Buffer Delay</div>
      <div class="sx-mono text-sm font-semibold">
        {telemetry ? `${telemetry.fixed_buffer_ms.toFixed(3)} ms (256f)` : '256 frames'}
      </div>
    </div>
    <div class="rounded-md border border-[var(--sx-border)] p-2">
      <div class="text-[var(--sx-muted)]">Queue Wait</div>
      <div class="sx-mono text-sm font-semibold">
        {telemetry ? `${telemetry.queue_wait_last_us.toFixed(1)} us` : '—'}
      </div>
    </div>
    <div class="rounded-md border border-[var(--sx-border)] p-2">
      <div class="text-[var(--sx-muted)]">Misses / Overruns</div>
      <div class="sx-mono text-sm font-semibold">
        {telemetry ? `${telemetry.deadline_misses} / ${telemetry.overrun_hops}` : '—'}
      </div>
    </div>
  </div>
</div>
