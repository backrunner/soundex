<script lang="ts">
  import { onDestroy } from 'svelte';
  import { dbfsToRgb } from '#lib/colormap.js';
  import type { BatchProcessResponse, TrackSummary } from '#lib/types.js';

  interface Props {
    track: TrackSummary | null;
    presetId: string;
  }

  let { track, presetId }: Props = $props();

  type ListenMode = 'wet' | 'dry' | 'delta';

  let running = $state(false);
  let errorMsg = $state('');
  let statusText = $state('Run one-shot batch enhancement to generate LTAS, spectrograms, metrics, and WAV downloads.');
  let result = $state<BatchProcessResponse | null>(null);
  let listenMode = $state<ListenMode>('wet');

  let playing = $state(false);
  let playPosition = $state(0);
  let durationSec = $state(0);

  let ltasCanvas = $state<HTMLCanvasElement | null>(null);
  let drySpecCanvas = $state<HTMLCanvasElement | null>(null);
  let wetSpecCanvas = $state<HTMLCanvasElement | null>(null);

  let ctx: AudioContext | null = null;
  let dryBuf: AudioBuffer | null = null;
  let wetBuf: AudioBuffer | null = null;
  let deltaBuf: AudioBuffer | null = null;
  let nodes: Array<{ src: AudioBufferSourceNode; gain: GainNode }> = [];
  let startWall = 0;
  let startOffset = 0;
  let timerId = 0;

  async function runBatch() {
    if (!track) return;
    stopPlayback();
    running = true;
    errorMsg = '';
    statusText = `Processing full audio buffer with ${presetId}…`;

    try {
      const resp = await fetch('/api/batch/process', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ track_id: track.track_id, preset_id: presetId })
      });
      const body = await resp.json();
      if (!resp.ok) {
        throw new Error(body.error || 'Batch processing failed');
      }
      result = body as BatchProcessResponse;
      statusText = `Completed in ${result.elapsed_ms.toFixed(1)} ms (${result.rtf.toFixed(4)}x RTF, ${result.ms_per_hop_mean.toFixed(3)} ms/hop).`;
      await loadJobAudio(result.job_id);
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
      statusText = errorMsg;
    } finally {
      running = false;
    }
  }

  async function loadJobAudio(jobId: string) {
    if (!ctx) {
      ctx = new AudioContext();
    }
    const fetchDecode = async (kind: ListenMode) => {
      const res = await fetch(`/api/batch/audio/${jobId}/${kind}?depth=32f`);
      if (!res.ok) throw new Error(`Failed loading ${kind} WAV`);
      const arr = await res.arrayBuffer();
      return await ctx!.decodeAudioData(arr);
    };
    const [d, w, dl] = await Promise.all([
      fetchDecode('dry'),
      fetchDecode('wet'),
      fetchDecode('delta')
    ]);
    dryBuf = d;
    wetBuf = w;
    deltaBuf = dl;
    durationSec = w.duration;
    playPosition = 0;
    startOffset = 0;
  }

  function startPlayback() {
    if (!ctx || !dryBuf || !wetBuf || !deltaBuf) return;
    if (ctx.state === 'suspended') {
      void ctx.resume();
    }
    teardownSources();
    const now = ctx.currentTime + 0.02;
    const bufs: Array<{ mode: ListenMode; buf: AudioBuffer }> = [
      { mode: 'dry', buf: dryBuf },
      { mode: 'wet', buf: wetBuf },
      { mode: 'delta', buf: deltaBuf }
    ];
    nodes = bufs.map(({ mode, buf }) => {
      const src = ctx!.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      const gain = ctx!.createGain();
      gain.gain.setValueAtTime(mode === listenMode ? 1 : 0, now);
      src.connect(gain);
      gain.connect(ctx!.destination);
      src.start(now, startOffset % Math.max(0.01, durationSec));
      return { src, gain };
    });
    startWall = ctx.currentTime - startOffset;
    playing = true;
    timerId = window.setInterval(() => {
      if (ctx && playing && durationSec > 0) {
        playPosition = (ctx.currentTime - startWall) % durationSec;
      }
    }, 60);
  }

  function pausePlayback() {
    if (ctx && playing && durationSec > 0) {
      startOffset = (ctx.currentTime - startWall) % durationSec;
      playPosition = startOffset;
    }
    teardownSources();
    playing = false;
  }

  function stopPlayback() {
    teardownSources();
    playing = false;
    startOffset = 0;
    playPosition = 0;
  }

  function teardownSources() {
    if (timerId) {
      clearInterval(timerId);
      timerId = 0;
    }
    for (const n of nodes) {
      try {
        n.src.stop();
        n.src.disconnect();
        n.gain.disconnect();
      } catch {
        // Ignore already stopped sources
      }
    }
    nodes = [];
  }

  function setListenMode(mode: ListenMode) {
    listenMode = mode;
    if (!ctx || nodes.length !== 3) return;
    const now = ctx.currentTime;
    const order: ListenMode[] = ['dry', 'wet', 'delta'];
    nodes.forEach((n, idx) => {
      const target = order[idx] === mode ? 1 : 0;
      n.gain.gain.cancelScheduledValues(now);
      n.gain.gain.setValueAtTime(n.gain.gain.value, now);
      n.gain.gain.linearRampToValueAtTime(target, now + 0.008);
    });
  }

  function seekBatch(sec: number) {
    startOffset = sec;
    playPosition = sec;
    if (playing) {
      startPlayback();
    }
  }

  $effect(() => {
    if (!result) return;
    drawLtas(result);
    drawSpectrogramGrid(
      drySpecCanvas,
      result.report.dry_spectrogram_db,
      result.report.spectrogram_cols,
      result.report.spectrogram_rows,
      'Before (Dry Input)'
    );
    drawSpectrogramGrid(
      wetSpecCanvas,
      result.report.wet_spectrogram_db,
      result.report.spectrogram_cols,
      result.report.spectrogram_rows,
      `After (${result.preset.id})`
    );
  });

  function drawLtas(res: BatchProcessResponse) {
    if (!ltasCanvas) return;
    const c = ltasCanvas.getContext('2d');
    if (!c) return;
    const w = ltasCanvas.width;
    const h = ltasCanvas.height;
    const padL = 46;
    const padR = 16;
    const padT = 18;
    const padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const nyquist = res.sample_rate / 2;
    const minHz = 40;

    const fx = (hz: number) =>
      padL + (Math.log10(Math.max(minHz, Math.min(nyquist, hz)) / minHz) / Math.log10(nyquist / minHz)) * plotW;
    const dy = (db: number) => padT + ((0 - Math.max(-100, Math.min(0, db))) / 100) * plotH;

    c.clearRect(0, 0, w, h);
    c.fillStyle = '#09111f';
    c.fillRect(0, 0, w, h);

    c.font = '11px ui-monospace, SFMono-Regular, monospace';
    c.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    c.fillStyle = '#94a3b8';

    for (const db of [-20, -40, -60, -80, -100]) {
      const y = dy(db);
      c.beginPath();
      c.moveTo(padL, y);
      c.lineTo(padL + plotW, y);
      c.stroke();
      c.fillText(`${db}`, 6, y + 4);
    }
    for (const hz of [50, 100, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]) {
      if (hz > nyquist) continue;
      const x = fx(hz);
      c.beginPath();
      c.moveTo(x, padT);
      c.lineTo(x, padT + plotH);
      c.stroke();
      c.fillText(hz >= 1000 ? `${hz / 1000}k` : `${hz}`, x - 9, h - 7);
    }

    const dry = res.report.dry_ltas_db;
    const wet = res.report.wet_ltas_db;
    const df = res.report.ltas_freq_step_hz;

    // Shaded difference where Wet > Dry
    c.beginPath();
    for (let k = 1; k < dry.length; k++) {
      const x = fx(k * df);
      const y = dy(wet[k]);
      if (k === 1) c.moveTo(x, y);
      else c.lineTo(x, y);
    }
    for (let k = dry.length - 1; k >= 1; k--) {
      c.lineTo(fx(k * df), dy(Math.min(dry[k], wet[k])));
    }
    c.closePath();
    c.fillStyle = 'rgba(34, 211, 238, 0.22)';
    c.fill();

    const drawCurve = (vals: number[], color: string, width: number) => {
      c.beginPath();
      for (let k = 1; k < vals.length; k++) {
        const x = fx(k * df);
        const y = dy(vals[k]);
        if (k === 1) c.moveTo(x, y);
        else c.lineTo(x, y);
      }
      c.strokeStyle = color;
      c.lineWidth = width;
      c.stroke();
    };
    drawCurve(dry, '#f59e0b', 1.85);
    drawCurve(wet, '#22d3ee', 2.25);
  }

  function drawSpectrogramGrid(
    canvasEl: HTMLCanvasElement | null,
    grid: number[],
    cols: number,
    rows: number,
    title: string
  ) {
    if (!canvasEl || grid.length !== cols * rows) return;
    const ctx2d = canvasEl.getContext('2d');
    if (!ctx2d) return;

    const img = ctx2d.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      // Invert vertical orientation: row 0 at bottom (low freq), rows-1 at top (Nyquist)
      const destRow = rows - 1 - r;
      for (let c = 0; c < cols; c++) {
        const [red, grn, blu] = dbfsToRgb(grid[r * cols + c], -96, -6);
        const p = (destRow * cols + c) * 4;
        img.data[p] = red;
        img.data[p + 1] = grn;
        img.data[p + 2] = blu;
        img.data[p + 3] = 255;
      }
    }

    const tmp = document.createElement('canvas');
    tmp.width = cols;
    tmp.height = rows;
    tmp.getContext('2d')?.putImageData(img, 0, 0);

    ctx2d.fillStyle = '#09111f';
    ctx2d.fillRect(0, 0, canvasEl.width, canvasEl.height);
    ctx2d.imageSmoothingEnabled = false;
    ctx2d.drawImage(tmp, 0, 22, canvasEl.width, canvasEl.height - 22);
    ctx2d.font = '12px ui-monospace, SFMono-Regular, monospace';
    ctx2d.fillStyle = '#e2e8f0';
    ctx2d.fillText(title, 8, 15);
  }

  onDestroy(() => {
    stopPlayback();
    if (ctx) void ctx.close();
  });
</script>

<div class="grid gap-4">
  <div class="sx-card grid gap-3">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <button
        type="button"
        class="sx-btn sx-btn-primary"
        disabled={!track || running}
        onclick={runBatch}
      >
        {running ? 'Processing Full File…' : 'Process Full File (One-Shot)'}
      </button>
      <span role="status" aria-live="polite" class="text-xs text-[var(--sx-muted)]">
        {statusText}
      </span>
    </div>

    {#if running}
      <progress class="sx-progress" aria-label="One-shot audio enhancement progress"></progress>
    {:else if result}
      <progress class="sx-progress" max={100} value={100} aria-label="Batch enhancement completed"></progress>
    {/if}

    {#if errorMsg}
      <p class="text-sm font-medium text-[var(--sx-danger)]">{errorMsg}</p>
    {/if}
  </div>

  {#if result}
    <div class="sx-card grid gap-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div class="flex flex-wrap items-center gap-2">
          <button
            type="button"
            class="sx-btn sx-btn-primary"
            onclick={() => (playing ? pausePlayback() : startPlayback())}
          >
            {playing ? 'Pause A/B Player' : 'Play A/B Player'}
          </button>
          <button type="button" class="sx-btn" onclick={stopPlayback}>Stop</button>
        </div>

        <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Batch Audition Mode">
          {#each ['wet', 'dry', 'delta'] as const as m}
            <button
              type="button"
              class={`sx-btn ${listenMode === m ? 'sx-btn-active' : ''}`}
              aria-pressed={listenMode === m}
              onclick={() => setListenMode(m)}
            >
              {m === 'wet' ? 'Wet (Restored)' : m === 'dry' ? 'Dry (Input)' : 'Delta (Wet - Dry)'}
            </button>
          {/each}
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <span class="sx-mono text-xs text-[var(--sx-muted)]">
          {playPosition.toFixed(1)}s / {durationSec.toFixed(1)}s
        </span>
        <input
          type="range"
          min={0}
          max={Math.max(0.1, durationSec)}
          step={0.1}
          value={playPosition}
          class="sx-control-accent flex-1"
          aria-label="Seek batch audio player"
          onchange={(e) => seekBatch(Number((e.currentTarget as HTMLInputElement).value))}
        />
      </div>

      <div class="flex flex-wrap items-center gap-2 border-t border-[var(--sx-border)] pt-3 text-xs">
        <span class="font-semibold text-[var(--sx-muted)]">Download Output WAV:</span>
        <a
          class="sx-btn"
          href={`/api/batch/audio/${result.job_id}/wet?depth=16&download=1`}
          download
        >
          Wet 16-bit WAV
        </a>
        <a
          class="sx-btn"
          href={`/api/batch/audio/${result.job_id}/wet?depth=24&download=1`}
          download
        >
          Wet 24-bit WAV
        </a>
        <a
          class="sx-btn"
          href={`/api/batch/audio/${result.job_id}/wet?depth=32f&download=1`}
          download
        >
          Wet 32-bit Float WAV
        </a>
        <a
          class="sx-btn"
          href={`/api/batch/audio/${result.job_id}/delta?depth=24&download=1`}
          download
        >
          Delta Residual (24-bit)
        </a>
      </div>
    </div>

    <div class="sx-card viz-card">
      <h3 class="mb-1 text-sm font-semibold">Long-Term Average Spectrum (LTAS, 257 Bins)</h3>
      <p class="mb-2 text-xs text-[var(--sx-muted)]">
        Amber = Original Dry Input, Cyan = Restored Wet Output ({result.preset.label})
      </p>
      <canvas
        bind:this={ltasCanvas}
        width={760}
        height={240}
        class="w-full rounded-md border border-[var(--sx-border)]"
        aria-label="Long-term average spectrum comparison before and after batch processing"
      ></canvas>
    </div>

    <div class="grid gap-4 md:grid-cols-2">
      <div class="sx-card viz-card">
        <canvas
          bind:this={drySpecCanvas}
          width={480}
          height={240}
          class="w-full rounded-md border border-[var(--sx-border)]"
          aria-label="Before spectrogram heatmap"
        ></canvas>
      </div>
      <div class="sx-card viz-card">
        <canvas
          bind:this={wetSpecCanvas}
          width={480}
          height={240}
          class="w-full rounded-md border border-[var(--sx-border)]"
          aria-label="After spectrogram heatmap"
        ></canvas>
      </div>
    </div>

    <div class="sx-card">
      <h3 id="batch-metrics-heading" class="mb-3 text-sm font-semibold">
        One-Shot Acoustic &amp; Compute Metrics
      </h3>
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div tabindex="0" role="region" aria-labelledby="batch-metrics-heading" class="sx-table-region">
        <table class="sx-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Dry Input</th>
              <th>Restored Wet</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">RMS Level</th>
              <td style="--cell-label: 'Dry Input'">{result.report.rms_dbfs_dry.toFixed(2)} dBFS</td>
              <td style="--cell-label: 'Restored Wet'">{result.report.rms_dbfs_wet.toFixed(2)} dBFS</td>
              <td style="--cell-label: 'Notes'">Program RMS calibrated to full scale</td>
            </tr>
            <tr>
              <th scope="row">Peak Level</th>
              <td style="--cell-label: 'Dry Input'">{result.report.peak_dbfs_dry.toFixed(2)} dBFS</td>
              <td style="--cell-label: 'Restored Wet'">{result.report.peak_dbfs_wet.toFixed(2)} dBFS</td>
              <td style="--cell-label: 'Notes'">SmoothKnee limiter ceiling 0.95 (-0.45 dBFS)</td>
            </tr>
            <tr>
              <th scope="row">8–16 kHz Energy Delta</th>
              <td style="--cell-label: 'Dry Input'">0.00 dB</td>
              <td style="--cell-label: 'Restored Wet'">{result.report.high_band_energy_delta_db >= 0 ? '+' : ''}{result.report.high_band_energy_delta_db.toFixed(2)} dB</td>
              <td style="--cell-label: 'Notes'">High-band LTAS energy change</td>
            </tr>
            <tr>
              <th scope="row">Preserved (&le; 4 kHz) LSD</th>
              <td style="--cell-label: 'Dry Input'">—</td>
              <td style="--cell-label: 'Restored Wet'">{result.report.preserved_low_band_lsd_db.toFixed(4)} dB</td>
              <td style="--cell-label: 'Notes'">Crossover protects surviving low frequencies</td>
            </tr>
            {#if result.report.stereo_side_mid_8_14k_dry_db !== null && result.report.stereo_side_mid_8_14k_wet_db !== null}
              <tr>
                <th scope="row">8–14 kHz Side/Mid</th>
                <td style="--cell-label: 'Dry Input'">{result.report.stereo_side_mid_8_14k_dry_db.toFixed(2)} dB</td>
                <td style="--cell-label: 'Restored Wet'">{result.report.stereo_side_mid_8_14k_wet_db.toFixed(2)} dB</td>
                <td style="--cell-label: 'Notes'">Treble stereo width metric</td>
              </tr>
            {/if}
            <tr>
              <th scope="row">Throughput / Compute</th>
              <td style="--cell-label: 'Dry Input'">{result.duration_secs.toFixed(2)} s audio</td>
              <td style="--cell-label: 'Restored Wet'">{result.elapsed_ms.toFixed(1)} ms ({result.rtf.toFixed(4)}x RTF)</td>
              <td style="--cell-label: 'Notes'">{result.ms_per_hop_mean.toFixed(3)} ms mean per 128-frame hop</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  {/if}
</div>
