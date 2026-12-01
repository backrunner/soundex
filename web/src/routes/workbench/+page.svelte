<script lang="ts">
  import { onMount } from 'svelte';
  import { RootLayout } from 'svedocs/theme';
  import loadSearch from 'virtual:svedocs/search-loader';
  import themeComponents from 'virtual:svedocs/theme-components';
  import { ensureFocusGroupPolyfill } from '#lib/focusgroup.js';
  import type { PresetInfo, SampleEntry, TrackSummary } from '#lib/types.js';
  import StreamLab from '#lib/components/StreamLab.svelte';
  import BatchLab from '#lib/components/BatchLab.svelte';

  let { data } = $props();

  let presets = $state<PresetInfo[]>([]);
  let samples = $state<SampleEntry[]>([]);
  let selectedPresetId = $state('spectral-dsp');
  let selectedSampleId = $state('synth-lp10k-stereo');
  let track = $state<TrackSummary | null>(null);
  let uploading = $state(false);
  let dragOver = $state(false);
  let errorBanner = $state('');
  let activeTab = $state<'stream' | 'batch'>('stream');
  let fileInputEl = $state<HTMLInputElement | null>(null);

  onMount(async () => {
    await ensureFocusGroupPolyfill();
    try {
      const [presetRes, sampleRes] = await Promise.all([
        fetch('/api/presets'),
        fetch('/api/audio/samples')
      ]);
      if (presetRes.ok) {
        presets = (await presetRes.json()) as PresetInfo[];
        const firstAvailable = presets.find((p) => p.available);
        if (firstAvailable) selectedPresetId = firstAvailable.id;
      }
      if (sampleRes.ok) {
        samples = (await sampleRes.json()) as SampleEntry[];
        if (samples.length > 0) {
          selectedSampleId = samples[0].id;
          await loadSampleClip(selectedSampleId);
        }
      }
    } catch {
      errorBanner = 'Cannot reach soundex-server on /api. Run `make dev` to launch both server and UI.';
    }
  });

  async function loadSampleClip(sampleId: string) {
    uploading = true;
    errorBanner = '';
    try {
      const res = await fetch('/api/audio/load-sample', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sample_id: sampleId })
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error || 'Failed to load sample clip');
      track = body as TrackSummary;
    } catch (err) {
      errorBanner = err instanceof Error ? err.message : String(err);
    } finally {
      uploading = false;
    }
  }

  async function uploadFile(file: File) {
    uploading = true;
    errorBanner = '';
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch('/api/audio/upload', { method: 'POST', body: form });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error || 'Failed to decode uploaded audio');
      track = body as TrackSummary;
    } catch (err) {
      errorBanner = err instanceof Error ? err.message : String(err);
    } finally {
      uploading = false;
    }
  }

  function handleFileChange(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    const f = input.files?.[0];
    if (f) void uploadFile(f);
  }

  function handleDrop(ev: DragEvent) {
    ev.preventDefault();
    dragOver = false;
    const f = ev.dataTransfer?.files?.[0];
    if (f) void uploadFile(f);
  }
</script>

<RootLayout
  config={data.config}
  pages={data.pages}
  tree={data.tree}
  {loadSearch}
  {themeComponents}
  headTitle="Audio Lab — Real-Time Stream & Batch Workbench"
  headDescription="Inspect real-time spectral extension, worker latency, and whole-file restoration."
  mobileCurrentPath="/workbench"
>
  <main id="content" class="sx-shell">
    <header class="flex flex-wrap items-end justify-between gap-4">
      <div>
        <p class="text-xs font-semibold uppercase tracking-widest text-[var(--sx-accent)]">
          SoundEx Instrumentation Workbench
        </p>
        <h1 class="text-2xl font-bold tracking-tight sm:text-3xl">Audio Lab</h1>
        <p class="mt-1 max-w-2xl text-sm text-[var(--sx-muted)]">
          Import any lossless or lossy recording (WAV, FLAC, MP3, AAC/M4A, OGG) to measure real-time
          128-frame streaming latency and spectral extension, or run full-track one-shot enhancement.
        </p>
      </div>
      <a class="sx-btn" href="/abx">Open Blind ABX Studio →</a>
    </header>

    {#if errorBanner}
      <div class="sx-card border-[var(--sx-danger)] text-sm text-[var(--sx-danger)]" role="alert">
        {errorBanner}
      </div>
    {/if}

    <section class="sx-card grid gap-4" aria-label="Audio Source and Preset Selection">
      <div class="grid gap-4 lg:grid-cols-3">
        <!-- Upload dropzone -->
        <div
          role="region"
          aria-label="Audio File Dropzone"
          class={`flex flex-col justify-between rounded-lg border-2 border-dashed p-3.5 transition-colors ${
            dragOver ? 'border-[var(--sx-accent)] bg-[var(--sx-accent-soft)]' : 'border-[var(--sx-border)]'
          }`}
          ondragover={(e) => {
            e.preventDefault();
            dragOver = true;
          }}
          ondragleave={() => (dragOver = false)}
          ondrop={handleDrop}
        >
          <div class="text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
            Import Audio File
          </div>
          <p class="my-1.5 text-xs text-[var(--sx-muted)]">
            Drag &amp; drop WAV / FLAC / MP3 / AAC / M4A / OGG (auto-resampled cleanly if needed).
          </p>
          <div>
            <input
              bind:this={fileInputEl}
              type="file"
              accept=".wav,.flac,.mp3,.aac,.m4a,.ogg,audio/*"
              class="sx-visually-hidden"
              id="workbench-audio-upload"
              onchange={handleFileChange}
            />
            <button
              type="button"
              class="sx-btn w-full"
              disabled={uploading}
              onclick={() => fileInputEl?.click()}
            >
              {uploading ? 'Decoding…' : 'Choose Audio File'}
            </button>
          </div>
        </div>

        <!-- Sample picker -->
        <div class="flex flex-col justify-between gap-2 rounded-lg border border-[var(--sx-border)] p-3.5">
          <label for="sample-select" class="text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
            Built-In Diagnostic / Local Samples
          </label>
          <select
            id="sample-select"
            bind:value={selectedSampleId}
            class="rounded-md border border-[var(--sx-border)] bg-[var(--sx-surface)] px-2.5 py-2 text-sm"
          >
            {#each samples as s}
              <option value={s.id}>{s.label}</option>
            {/each}
          </select>
          <button
            type="button"
            class="sx-btn"
            disabled={uploading || samples.length === 0}
            onclick={() => loadSampleClip(selectedSampleId)}
          >
            Load Selected Sample
          </button>
        </div>

        <!-- Preset picker -->
        <div class="flex flex-col justify-between gap-2 rounded-lg border border-[var(--sx-border)] p-3.5">
          <label for="preset-select" class="text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
            Enhancement Model / DSP Preset
          </label>
          <select
            id="preset-select"
            bind:value={selectedPresetId}
            class="rounded-md border border-[var(--sx-border)] bg-[var(--sx-surface)] px-2.5 py-2 text-sm"
          >
            {#each presets as p}
              <option value={p.id} disabled={!p.available}>
                {p.label}{p.available ? '' : ' (weights missing locally)'}
              </option>
            {/each}
          </select>
          {#if presets.find((p) => p.id === selectedPresetId)}
            <p class="text-xs text-[var(--sx-muted)]">
              {presets.find((p) => p.id === selectedPresetId)?.description}
            </p>
          {/if}
        </div>
      </div>

      {#if track}
        <div class="flex flex-wrap items-center gap-2 border-t border-[var(--sx-border)] pt-3 text-xs">
          <span class="font-semibold">Loaded:</span>
          <span class="sx-pill">{track.name}</span>
          <span class="sx-pill sx-mono">{track.sample_rate} Hz</span>
          <span class="sx-pill sx-mono">{track.channels}ch ({track.codec})</span>
          <span class="sx-pill sx-mono">{track.duration_secs.toFixed(2)}s</span>
          <span class="sx-pill sx-mono">
            Mean Cutoff: {(track.detected_bandwidth_hz / 1000).toFixed(2)} kHz
          </span>
          <span class="sx-pill sx-mono">
            Enhance Active: {(track.enhancement_ratio * 100).toFixed(1)}%
          </span>
          {#if track.resampled}
            <span class="sx-pill sx-pill-warn sx-mono">
              Resampled {track.source_sample_rate} → {track.sample_rate} Hz
            </span>
          {/if}
        </div>
      {/if}
    </section>

    <section aria-label="Workbench Processing Modes">
      <div role="tablist" aria-label="Processing Mode" focusgroup="tablist nomemory" class="sx-tablist">
        <button
          id="tab-stream"
          role="tab"
          type="button"
          class="sx-tab"
          aria-selected={activeTab === 'stream'}
          aria-controls="panel-stream"
          focusgroupstart={activeTab === 'stream' ? '' : undefined}
          onclick={() => (activeTab = 'stream')}
        >
          Real-Time Stream Mode
        </button>
        <button
          id="tab-batch"
          role="tab"
          type="button"
          class="sx-tab"
          aria-selected={activeTab === 'batch'}
          aria-controls="panel-batch"
          focusgroupstart={activeTab === 'batch' ? '' : undefined}
          onclick={() => (activeTab = 'batch')}
        >
          One-Shot Batch Mode
        </button>
      </div>

      <div
        id="panel-stream"
        role="tabpanel"
        aria-labelledby="tab-stream"
        class="sx-tabpanel"
        hidden={activeTab === 'stream' ? undefined : 'until-found'}
        onbeforematch={() => (activeTab = 'stream')}
      >
        <div class="sx-tabpanel-inner">
          <StreamLab {track} presetId={selectedPresetId} />
        </div>
      </div>

      <div
        id="panel-batch"
        role="tabpanel"
        aria-labelledby="tab-batch"
        class="sx-tabpanel"
        hidden={activeTab === 'batch' ? undefined : 'until-found'}
        onbeforematch={() => (activeTab = 'batch')}
      >
        <div class="sx-tabpanel-inner">
          <BatchLab {track} presetId={selectedPresetId} />
        </div>
      </div>
    </section>
  </main>
</RootLayout>
